"""ZIP decoding and subset selection must preserve the teacher's paired protocol."""
import importlib.util
from pathlib import Path
import zipfile

import cv2
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "vimeo_runner", Path(__file__).parents[1] / "scripts/run_vimeo_benchmark.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_subset_is_deterministic_and_spans_list():
    sequences = [str(i) for i in range(7824)]
    picked = runner.select_sequences(sequences, 100)
    assert len(picked) == len(set(picked)) == 100
    assert picked[0] == "0" and picked[-1] == "7823"
    assert picked == runner.select_sequences(sequences, 100)
    with pytest.raises(ValueError):
        runner.select_sequences(sequences, 0)


def test_zip_decode_preserves_rgb_and_missing_gt_fails(tmp_path):
    image = np.zeros((8, 12, 3), dtype=np.uint8)
    image[..., 2] = 255  # OpenCV BGR red
    ok, png = cv2.imencode(".png", image)
    assert ok
    path = tmp_path / "sample.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(runner.ROOT + "target/a/b/im4.png", png.tobytes())
    with zipfile.ZipFile(path) as archive:
        decoded = runner.read_frame(archive, "target/a/b/im4.png")
        np.testing.assert_array_equal(decoded[0, 0], [1, 0, 0])
        with pytest.raises(KeyError):
            runner.read_frame(archive, "target/a/b/im3.png")
