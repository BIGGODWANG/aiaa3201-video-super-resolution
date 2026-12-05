from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path


MODELS = {
    "edvr": {
        "url": "https://download.openmmlab.com/mmediting/restorers/edvr/edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth",
        "filename": "edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth",
    },
    "basicvsr": {
        "url": "https://download.openmmlab.com/mmediting/restorers/basicvsr/basicvsr_reds4_20120409-0e599677.pth",
        "filename": "basicvsr_reds4_20120409-0e599677.pth",
    },
    "realesrgan": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "filename": "RealESRGAN_x4plus.pth",
    },
    "tecogan_tf": {
        "url": "https://ge.in.tum.de/download/data/TecoGAN/model.zip",
        "filename": "TecoGAN_model.zip",
    },
}


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url)
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    mode = "ab" if offset else "wb"
    with urllib.request.urlopen(request) as response, partial.open(mode) as handle:
        total_header = response.headers.get("Content-Length")
        total = offset + int(total_header) if total_header else None
        downloaded = offset
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            downloaded += len(chunk)
            if total:
                print(f"\r{target.name}: {downloaded / total:6.1%}", end="", flush=True)
    partial.replace(target)
    print()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official pretrained checkpoints")
    parser.add_argument("models", nargs="+", choices=[*MODELS, "all"])
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    names = list(MODELS) if "all" in args.models else args.models
    for name in names:
        spec = MODELS[name]
        target = args.output_dir / spec["filename"]
        if not target.exists():
            download(spec["url"], target)
        print(f"{target} sha256={sha256(target)}")


if __name__ == "__main__":
    main()

