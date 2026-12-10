"""Create synchronized review loops and lossless center-frame contact sheets."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path("results/vimeo_full/demos")
OUT = Path("results/video_review")
METHODS = ["bicubic", "edvr", "basicvsr", "realesrgan", "tecogan", "adaptive_hybrid"]


def label(image, text):
    panel = np.zeros((image.shape[0] + 32, image.shape[1], 3), np.uint8)
    panel[32:] = image
    cv2.putText(panel, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .56, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for folder in sorted(ROOT.iterdir()):
        if not folder.is_dir():
            continue
        decoded = {}
        for method in METHODS:
            cap = cv2.VideoCapture(str(folder / f"{method}.mp4"))
            frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            cap.release()
            if len(frames) != 7:
                raise ValueError(f"Expected 7 frames: {folder}/{method}")
            decoded[method] = frames
        grids = []
        for index in range(7):
            panels = [label(decoded[m][index], m) for m in METHODS]
            grid = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])
            grids.append(grid)
        for mode, hold, cycles in [("slow", 12, 3), ("native_loop", 1, 36)]:
            path = OUT / f"{folder.name}_{mode}.mp4"
            height, width = grids[0].shape[:2]
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (width, height + 40))
            if not writer.isOpened():
                raise OSError(path)
            for cycle in range(cycles):
                for index, grid in enumerate(grids):
                    title = f"{folder.name} | frame {index+1}/7 | loop {cycle+1}/{cycles} | "
                    title += "SLOW: held frames, no interpolation" if mode == "slow" else "24 fps assumed; repeated clip"
                    canvas = np.zeros((height + 40, width, 3), np.uint8)
                    canvas[40:] = grid
                    cv2.putText(canvas, title, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1, cv2.LINE_AA)
                    for _ in range(hold):
                        writer.write(canvas)
            writer.release()
        # Original PNGs, no MP4 compression, one consistent view across methods.
        names = ["gt", "bicubic", "lanczos", "temporal_aligned", "compact_edsr",
                 "edvr", "basicvsr", "realesrgan", "tecogan", "adaptive_hybrid"]
        panels = []
        for name in names:
            image = cv2.imread(str(folder / f"{name}_im4.png"))
            if image is None:
                raise ValueError(f"Missing center PNG: {folder}/{name}")
            panels.append(label(image, "GT (reference)" if name == "gt" else name))
        sheet = np.vstack([np.hstack(panels[:5]), np.hstack(panels[5:])])
        if not cv2.imwrite(str(OUT / f"{folder.name}_center.png"), sheet):
            raise OSError(folder)
        print(folder.name, flush=True)


if __name__ == "__main__":
    main()
