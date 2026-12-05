# Checkpoints

Model weights are excluded from source control. The checked local experiment used:

- `edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth`
  - SHA-256: `e29b71b5eae845da91be7fa797cbd2e0a1531c4db9da888869f697f81e0f1c51`
  - official OpenMMLab EDVR-M x4 checkpoint trained on REDS;

- `basicvsr_reds4_20120409-0e599677.pth`
  - SHA-256: `0e59967787d309cee4f126c38e08ec644ca35933430996a7014954a45e373a31`
  - official OpenMMLab REDS4 checkpoint;
- `RealESRGAN_x4plus.pth`
  - SHA-256: `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1`
  - official Real-ESRGAN x4plus generator;
- `TecoGAN_official_x4.pth`
  - SHA-256: `20f6b2bc20a20346907ba67b61fa1194c92e3870089d9c7aa3f0bf55f94c2e98`
  - converted without numerical retraining from the official TensorFlow TecoGAN checkpoint;
  - source `model.zip` SHA-256: `f503ce1c06fb926541d4f870e3746f9d51d7305d801a9b763a42faccf3de4b15`;
- `compact_edsr_x4.pt`
  - SHA-256: `a247983e0a316eabf9c47365a5d1fa4075c4ec2e582f51868983df453229861d`
  - locally trained for 20 epochs, 100 steps per epoch, seed 3201, using the
    independent Night Flight frames documented in `data/README.md`.

URLs and third-party license notes are recorded in `THIRD_PARTY.md`.

