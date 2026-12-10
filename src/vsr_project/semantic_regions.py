"""Pretrained semantic texture routing, scene-text detection and face protection."""
import os
os.environ.setdefault('USE_TF', '0')
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F


class SemanticRegions:
    def __init__(self, device, checkpoint_root='checkpoints'):
        from transformers import SegformerForSemanticSegmentation
        root = Path(checkpoint_root)
        self.device = device
        self.segmenter = SegformerForSemanticSegmentation.from_pretrained(
            root / 'segformer_b0', local_files_only=True).to(device).eval()
        self.texture_ids = [i for i, name in self.segmenter.config.id2label.items()
                            if name in {'grass', 'tree', 'plant', 'water', 'sea', 'field', 'river', 'waterfall'}]
        self.person_id = next(i for i, name in self.segmenter.config.id2label.items() if name == 'person')
        self.text = cv2.dnn_TextDetectionModel_DB(cv2.dnn.readNet(str(root / 'text_detection_ppocrv3.onnx')))
        self.text.setBinaryThreshold(.3).setPolygonThreshold(.5).setUnclipRatio(2.0).setMaxCandidates(200)
        self.text.setInputSize(736, 736)
        self.text.setInputMean((123.675, 116.28, 103.53))
        self.text.setInputScale(1.0 / 255 / np.array([.229, .224, .225]))
        self.faces = cv2.FaceDetectorYN.create(str(root / 'face_detection_yunet.onnx'), '', (320, 320), .7)

    @torch.inference_mode()
    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float()[None].to(self.device)
        tensor = F.interpolate(tensor, (512, 512), mode='bilinear', align_corners=False)
        mean = tensor.new_tensor([.485, .456, .406])[None, :, None, None]
        std = tensor.new_tensor([.229, .224, .225])[None, :, None, None]
        logits = self.segmenter(pixel_values=(tensor-mean)/std).logits
        probabilities = F.interpolate(logits, (h, w), mode='bilinear', align_corners=False).softmax(1)[0]
        texture = probabilities[self.texture_ids].sum(0).cpu().numpy()
        person = probabilities[self.person_id].cpu().numpy() > .35
        uint8 = np.uint8(np.clip(rgb * 255 + .5, 0, 255))
        text_mask = np.zeros((h, w), np.uint8)
        boxes, scores = self.text.detect(cv2.cvtColor(uint8, cv2.COLOR_RGB2BGR))
        for box in boxes:
            cv2.fillPoly(text_mask, [np.int32(box)], 1)
        face_mask = np.zeros((h, w), np.uint8)
        self.faces.setInputSize((w,h))
        _, detected = self.faces.detect(cv2.cvtColor(uint8, cv2.COLOR_RGB2BGR))
        for box in ([] if detected is None else detected):
            x,y,fw,fh = [int(value) for value in box[:4]]
            pad = int(max(fw, fh) * .15)
            face_mask[max(0,y-pad):min(h,y+fh+pad), max(0,x-pad):min(w,x+fw+pad)] = 1
        protected = cv2.dilate((person | (text_mask > 0) | (face_mask > 0)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        # Reject uncertain texture labels; preserve all detected protected pixels exactly.
        eligible = texture * (texture > .5) * (~protected)
        return {'texture': texture.astype(np.float32), 'eligible': eligible.astype(np.float32),
                'protected': protected.astype(np.float32), 'text': text_mask.astype(np.float32),
                'face': face_mask.astype(np.float32), 'person': person.astype(np.float32)}
