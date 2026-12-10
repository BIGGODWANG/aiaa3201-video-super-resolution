# Third-party components

## Complete Part 3 additions

- `src/vsr_project/basicvsr_pp.py` adapts OpenMMLab MMagic's BasicVSRPlusPlusNet
  under Apache-2.0, retaining checkpoint keys and replacing MMCV DCNv2 with
  `torchvision.ops.deform_conv2d`. Source:
  https://github.com/open-mmlab/mmagic/blob/main/mmagic/models/editors/basicvsr_plusplus_net/basicvsr_plusplus_net.py
- BasicVSR++ REDS4 pretrained weights:
  https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth
- Semantic regions use NVIDIA SegFormer-B0 fine-tuned on ADE20K, with local
  Transformers inference. Canonical model:
  https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512
  The download used the same repository via hf-mirror.com because canonical
  downloads reset their connections. The source is not trained by this project.
- Scene-text detection uses OpenCV Zoo's PP-OCRv3 English text detector;
  preprocessing follows the official example, without a text recognition model:
  https://github.com/opencv/opencv_zoo/tree/main/models/text_detection_ppocr
- Face protection uses OpenCV Zoo's pretrained YuNet detector:
  https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- Source/reference downloads are for verification and implementation, not an
  endorsement. Pretrained weights remain outside version control. The local
  `checkpoints/part3_provenance.json` records actual downloaded file hashes.

The risk/gating MLP and training/evaluation scripts are original project code.
Semantic detectors can miss small text/faces; hard protection applies to detected
pixels, not a guarantee of perfect semantic recognition.

The project uses pretrained research models through small inference adapters.

## BasicVSR

`src/vsr_project/basicvsr.py` is an independent, dependency-light adaptation of the BasicVSR network definition in OpenMMLab MMagic, commit `0a560bba9b79ebe78574e1d4cbbdd0e798e63568`:

- https://github.com/open-mmlab/mmagic/blob/0a560bba9b79ebe78574e1d4cbbdd0e798e63568/mmagic/models/editors/basicvsr/basicvsr_net.py
- https://github.com/open-mmlab/mmagic/blob/0a560bba9b79ebe78574e1d4cbbdd0e798e63568/LICENSE

MMagic is distributed under the Apache License 2.0. Copyright remains with OpenMMLab contributors. The local adaptation removes the MMEngine/MMCV runtime dependency and retains checkpoint-compatible module names.

BasicVSR paper: Kelvin C. K. Chan et al., "BasicVSR: The Search for Essential Components in Video Super-Resolution and Beyond," CVPR 2021.

## EDVR

`src/vsr_project/edvr.py` is a dependency-light adaptation of the EDVR network
definition in OpenMMLab MMagic. It retains checkpoint-compatible names and uses
the equivalent `torchvision.ops.deform_conv2d` operator instead of requiring a
separate MMCV binary build.

- https://github.com/open-mmlab/mmagic/blob/main/mmagic/models/editors/edvr/edvr_net.py
- https://github.com/open-mmlab/mmagic/blob/main/LICENSE

MMagic is distributed under the Apache License 2.0. Copyright remains with
OpenMMLab contributors.

EDVR paper: Xintao Wang et al., "EDVR: Video Restoration with Enhanced
Deformable Convolutional Networks," CVPR Workshops 2019.

## Real-ESRGAN

Real-ESRGAN inference uses the official `RealESRGAN_x4plus.pth` checkpoint through the Spandrel architecture loader. Real-ESRGAN is distributed under the BSD 3-Clause license.

- https://github.com/xinntao/Real-ESRGAN
- https://github.com/chaiNNer-org/spandrel

Real-ESRGAN paper: Xintao Wang et al., "Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data," ICCV Workshops 2021.

## TecoGAN

`src/vsr_project/tecogan.py` is a dependency-light PyTorch inference adaptation
of the official TensorFlow TecoGAN generator and flow network. The original
checkpoint is converted tensor-for-tensor by
`scripts/convert_tecogan_checkpoint.py`; generator and FNet outputs were
validated against equivalent TensorFlow operations to below `1e-5` maximum
absolute error. TecoGAN is distributed under the Apache License 2.0.

- https://github.com/thunil/TecoGAN
- https://github.com/thunil/TecoGAN/blob/master/LICENSE

TecoGAN paper: Mengyu Chu et al., "Learning Temporal Coherence via
Self-Supervision for GAN-based Video Generation," ACM TOG 39(4), 2020.


## Final frozen semantic and disagreement models

BasicVSR++ and EDVR architecture adaptations retain the OpenMMLab/BasicSR attribution above. Final BasicVSR++ weights are the official REDS4 model; acquisition and fixed SHA are in scripts/download_part3_assets.py.

- VGG16 ImageNet1K V1 weights: PyTorch torchvision VGG16_Weights.IMAGENET1K_V1. The frozen relu3_3 feature subset is extracted without training; the original source URL and raw SHA are saved in checkpoints/vgg_disagreement/provenance.json.
- SegFormer-B0 ADE20K weights: nvidia/segformer-b0-finetuned-ade-512-512, obtained from the original model repository. Cite Xie et al., SegFormer, NeurIPS 2021. Model config/weights SHA and URLs are in scripts/download_part3_assets.py.
- PP-OCRv3 DB scene text detector and YuNet face detector: OpenCV Zoo original model assets, with fixed SHA and source URLs in scripts/download_part3_assets.py. Notices are retained in licenses/PP-OCR_APACHE-2.0.txt and licenses/YuNet_MIT.txt.

Downloaded pretrained weights and raw third-party datasets are not repackaged in the release. The reproducibility attachment includes the project's own trained compact EDSR checkpoint and generated dense uncertainty/Boolean maps.
