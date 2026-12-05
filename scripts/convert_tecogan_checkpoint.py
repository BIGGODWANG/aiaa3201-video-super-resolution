"""Convert the official TensorFlow 1.x TecoGAN checkpoint to PyTorch."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-prefix", type=Path, required=True,
        help="Path without .index/.data suffix, e.g. model/TecoGAN",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def conv(reader, name: str) -> torch.Tensor:
    return torch.from_numpy(reader.get_tensor(name)).permute(3, 2, 0, 1).contiguous()


def bias(reader, name: str) -> torch.Tensor:
    return torch.from_numpy(reader.get_tensor(name)).contiguous()


def main() -> None:
    args = parse_args()
    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError("Install tensorflow-cpu only for this one-time conversion") from error

    reader = tf.train.load_checkpoint(str(args.checkpoint_prefix))
    state: dict[str, torch.Tensor] = {}

    flow_scopes = [
        ("encoders.0", "encoder_1"), ("encoders.1", "encoder_2"),
        ("encoders.2", "encoder_3"), ("decoders.0", "decoder_1"),
        ("decoders.1", "decoder_2"), ("decoders.2", "decoder_3"),
    ]
    for torch_scope, tf_scope in flow_scopes:
        prefix = f"fnet/autoencode_unit/{tf_scope}"
        for number in (1, 2):
            base = f"{prefix}/conv_{number}/Conv"
            state[f"fnet.{torch_scope}.conv{number}.weight"] = conv(reader, base + "/weights")
            state[f"fnet.{torch_scope}.conv{number}.bias"] = bias(reader, base + "/biases")
    for torch_name, tf_name in (("output_conv1", "conv1"), ("output_conv2", "conv2")):
        base = f"fnet/autoencode_unit/output_stage/{tf_name}/Conv"
        state[f"fnet.{torch_name}.weight"] = conv(reader, base + "/weights")
        state[f"fnet.{torch_name}.bias"] = bias(reader, base + "/biases")

    generator = "generator/generator_unit"
    base = f"{generator}/input_stage/conv/Conv"
    state["generator.input_conv.weight"] = conv(reader, base + "/weights")
    state["generator.input_conv.bias"] = bias(reader, base + "/biases")
    for index in range(16):
        for number in (1, 2):
            base = f"{generator}/resblock_{index + 1}/conv_{number}/Conv"
            state[f"generator.resblocks.{index}.conv{number}.weight"] = conv(reader, base + "/weights")
            state[f"generator.resblocks.{index}.conv{number}.bias"] = bias(reader, base + "/biases")
    for number in (1, 2):
        base = f"{generator}/conv_tran2highres/conv_tran{number}/Conv2d_transpose"
        # TF transpose-convolution layout is [H, W, out, in], identical after
        # permuting to PyTorch's [in, out, H, W].
        state[f"generator.upconv{number}.weight"] = conv(reader, base + "/weights")
        state[f"generator.upconv{number}.bias"] = bias(reader, base + "/biases")
    base = f"{generator}/output_stage/conv/Conv"
    state["generator.output_conv.weight"] = conv(reader, base + "/weights")
    state["generator.output_conv.bias"] = bias(reader, base + "/biases")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": state,
            "metadata": {
                "source": "https://ge.in.tum.de/download/data/TecoGAN/model.zip",
                "source_repository": "https://github.com/thunil/TecoGAN",
                "architecture": "TecoGAN x4, 16 residual blocks",
                "source_format": "TensorFlow checkpoint",
            },
        },
        args.output,
    )
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"Saved {args.output} ({len(state)} tensors) sha256={digest}")


if __name__ == "__main__":
    main()
