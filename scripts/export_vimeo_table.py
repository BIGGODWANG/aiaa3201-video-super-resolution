"""Render the verified full Vimeo CSV as a report table."""
import csv
from pathlib import Path

names = {"bicubic": "Bicubic", "lanczos": "Lanczos", "temporal_aligned": "Aligned average",
         "compact_edsr": "Compact EDSR", "edvr": "EDVR", "basicvsr": "BasicVSR",
         "realesrgan": "Real-ESRGAN", "tecogan": "TecoGAN", "adaptive_hybrid": "Adaptive hybrid"}
rows = list(csv.DictReader(Path("results/vimeo_full/metrics_aggregate.csv").open()))
assert len(rows) == 9 and all(int(r["frames"]) == 7824 for r in rows)
lines = [r"\begin{table}[t]", r"\centering", r"\caption{Full supplied Vimeo test set: 7,824 center-frame targets. RGB, four-pixel HR crop. No paired temporal error is available.}",
         r"\label{tab:vimeo}", r"\setlength{\tabcolsep}{3pt}", r"\small",
         r"\begin{tabular}{lrrrr}", r"\toprule", r"Method & PSNR$\uparrow$ & SSIM$\uparrow$ & LPIPS$\downarrow$ & FID$\downarrow$\\", r"\midrule"]
for r in rows:
    lines.append(f"{names[r['method']]} & {float(r['psnr']):.3f} & {float(r['ssim']):.4f} & {float(r['lpips']):.4f} & {float(r['fid']):.3f}" + r"\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
Path("report/generated/vimeo_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
