from pathlib import Path
import torch,json,hashlib
from torchvision.models import VGG16_Weights
root=Path('checkpoints/vgg_disagreement');root.mkdir(exist_ok=True)
weights=VGG16_Weights.IMAGENET1K_V1
state=torch.hub.load_state_dict_from_url(weights.url,model_dir=str(root),check_hash=True,map_location='cpu')
features={k.removeprefix('features.'):v for k,v in state.items() if k.startswith('features.') and int(k.split('.')[1])<=14}
torch.save(features,root/'vgg16_relu3_3.pth')
raw=root/weights.url.rsplit('/',1)[-1]
with raw.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
(root/'provenance.json').write_text(json.dumps({'url':weights.url,'raw_sha256':digest,'weights':'ImageNet1K V1','layer':'relu3_3','features_indices':'0..15','training':False},indent=2))
print('VGG pretrained features ready',flush=True)
