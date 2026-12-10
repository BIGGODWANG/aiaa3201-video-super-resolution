"""Fetch the complete Part 3 assets with fixed SHA-256 verification."""
import argparse
import hashlib
import urllib.request
from pathlib import Path

ASSETS = {
 'basicvsr_plusplus_reds4.pth': (
  'https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth',
  'db622b2fd4caae0a4c63ab5e54f1cfef7a62a0f3b8ad101aba2eae068d928549'),
 'segformer_b0/config.json': (
  'https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/resolve/main/config.json',
  '209caa9091e4632f7c8883c11170cd08ad29af68b23c09590aa4a5befb1a2a7f'),
 'segformer_b0/model.safetensors': (
  'https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/resolve/main/model.safetensors',
  '6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9'),
 'text_detection_ppocrv3.onnx': (
  'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/text_detection_ppocr/text_detection_en_ppocrv3_2023may.onnx',
  '03f550c6b406fda8bf54bd8327815f6c7e2edd98cea02348c93d879254366587'),
 'face_detection_yunet.onnx': (
  'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx',
  '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4')}


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hf-mirror',action='store_true',help='Use hf-mirror.com for the same hash-verified HF assets')
    args=parser.parse_args()
    for name,(url,sha) in ASSETS.items():
        target=Path('checkpoints')/name;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists() or digest(target)!=sha:
            if args.hf_mirror:url=url.replace('https://huggingface.co/','https://hf-mirror.com/')
            partial=target.with_suffix(target.suffix+'.part')
            with urllib.request.urlopen(url,timeout=120) as response,partial.open('wb') as handle:
                while chunk:=response.read(1024*1024):handle.write(chunk)
            if digest(partial)!=sha:raise ValueError(f'Checksum mismatch: {name}; existing asset preserved')
            partial.replace(target)
        print(f'{name}: SHA-256 verified',flush=True)


if __name__=='__main__':main()
