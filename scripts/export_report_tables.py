from __future__ import annotations

import argparse
import csv
from pathlib import Path


LABELS = {
    "bicubic": "Bicubic",
    "lanczos": "Lanczos",
    "temporal_aligned": "Aligned average",
    "compact_edsr": "Compact EDSR",
    "basicvsr": "BasicVSR",
    "realesrgan": "Real-ESRGAN",
    "tecogan": "TecoGAN",
    "adaptive_hybrid": "Adaptive hybrid (ours)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export benchmark CSV files as LaTeX tables")
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--ablation", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def value(row: dict[str, str], key: str, digits: int, missing: str = "--") -> str:
    raw = row.get(key, "")
    if raw in ("", None):
        return missing
    return f"{float(raw):.{digits}f}"


def write_results(path: Path, rows: list[dict[str, str]]) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Aggregate REDS4 results. Higher is better for PSNR/SSIM; lower is better for LPIPS, temporal LPIPS error, FID, runtime, and memory. FID is computed over the complete dataset.}",
        r"\label{tab:main_results}",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Method & PSNR & SSIM & LPIPS$\downarrow$ & tLPIPS$\downarrow$ & FID$\downarrow$ & ms/frame$\downarrow$ & VRAM (MB)$\downarrow$\\",
        r"\midrule",
    ]
    for row in rows:
        method = LABELS.get(row["method"], row["method"].replace("_", r"\_"))
        seconds = row.get("seconds_per_frame", "")
        milliseconds = "--" if not seconds else f"{1000.0 * float(seconds):.1f}"
        lines.append(
            f"{method} & {value(row, 'psnr', 3)} & {value(row, 'ssim', 4)} & "
            f"{value(row, 'lpips', 4)} & {value(row, 'tlpips_error', 4)} & "
            f"{value(row, 'fid', 2)} & {milliseconds} & {value(row, 'peak_vram_mb', 0)}\\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def term(enabled: str) -> str:
    return r"\checkmark" if enabled.lower() == "true" else "--"


def write_ablation(path: Path, rows: list[dict[str, str]]) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Adaptive-fusion ablation on REDS4. $\tau$, $\delta$, and $\upsilon$ denote texture, expert-disagreement, and temporal-uncertainty terms.}",
        r"\label{tab:ablation}",
        r"\setlength{\tabcolsep}{6pt}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Configuration & $\alpha$ & $\tau$ & $\delta$ & $\upsilon$ & Mean $w$ & PSNR & SSIM & LPIPS$\downarrow$\\",
        r"\midrule",
    ]
    for row in rows:
        name = row["configuration"].replace("_", r"\_")
        lines.append(
            f"{name} & {value(row, 'max_weight', 2)} & {term(row['texture'])} & "
            f"{term(row['disagreement'])} & {term(row['temporal'])} & "
            f"{value(row, 'mean_perceptual_weight', 3)} & {value(row, 'psnr', 3)} & "
            f"{value(row, 'ssim', 4)} & {value(row, 'lpips', 4)}\\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_results(args.output / "results_table.tex", read_rows(args.metrics))
    if args.ablation:
        write_ablation(args.output / "ablation_table.tex", read_rows(args.ablation))
    print(f"Exported LaTeX tables to {args.output}")


if __name__ == "__main__":
    main()
