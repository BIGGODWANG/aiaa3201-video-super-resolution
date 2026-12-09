# Reproducibility record

- Python dependencies and package installation are defined in requirements.txt and pyproject.toml.
- Checkpoint URLs, hashes and provenance are documented in checkpoints/README.md and THIRD_PARTY.md.
- Dataset layout, hashes and evaluation restrictions are documented in data/README.md.
- Small aggregate benchmark CSVs are stored in benchmarks/.
- Evaluation uses x4 RGB reconstruction with four HR border pixels cropped.
- PSNR, SSIM, LPIPS, FID and temporal-LPIPS quantities are reported with their dataset-specific scope.
- Tests cover data shapes, metrics, model components and fusion behavior.
- Input datasets, large weights and generated videos are stored separately from source code.

No paired accuracy is assigned to unpaired real recordings. FID on correlated video frames is supporting evidence rather than an independent measure of reconstruction correctness.
