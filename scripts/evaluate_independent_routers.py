"""Frozen unseen-scene acceptance check for independently trained routers and mean weights."""
import os
os.environ.setdefault('USE_TF','0')
import json,csv,hashlib
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
from train_independent_routers import SingleMetricRouter,choose,WEIGHTS,ROOT
from vsr_project.independent_routers import average_weight_maps
from train_perceptual_router import y4m_frames
from vsr_project.perceptual_router import encode_patch
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.perceptual_metrics import LPIPSEvaluator,compute_lpips_metrics
from evaluate_perceptual_router import shuffled_weights
from evaluate_complete_fusion import stress


@torch.inference_mode()
def predict(models,lr,stable,generated,device):
    n,h,w,_=stable.shape;ys=np.linspace(0,h,int(np.ceil(h/64))+1,dtype=int);xs=np.linspace(0,w,int(np.ceil(w/64))+1,dtype=int)
    positions=[(y0,y1,x0,x1) for y0,y1 in zip(ys[:-1],ys[1:]) for x0,x1 in zip(xs[:-1],xs[1:])]
    up=np.stack([cv2.resize(image,(w,h)) for image in lr]);predictions={name:[] for name in models}
    for t in range(1,n):
        inputs=[]
        for y0,y1,x0,x1 in positions:
            cut=lambda image:image[y0:y1,x0:x1]
            inputs.append(encode_patch(*[cut(image) for image in [up[t],up[t-1],stable[t],generated[t],stable[t-1],generated[t-1]]],np.zeros((y1-y0,x1-x0),np.float32)))
        tensor=torch.from_numpy(np.stack(inputs)).to(device).float()/255
        for name,model in models.items():predictions[name].append(model(tensor).cpu().numpy())
    maps={}
    for name,values in predictions.items():
        weights=WEIGHTS[choose(np.mean(values,axis=0))];grid=np.zeros((h,w),np.float32)
        for v,(y0,y1,x0,x1) in zip(weights,positions):grid[y0:y1,x0:x1]=v
        maps[name]=np.repeat(grid[None],n,axis=0)
    maps['average']=average_weight_maps(maps['lpips'],maps['temporal'])
    return maps


def save_figure(gt,maps,path,title):
    from make_perceptual_weight_oracles import color
    canvas=Image.new('RGB',(1010,780),'white');d=ImageDraw.Draw(canvas);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    d.text((15,8),title,font=font,fill='black')
    images=[np.uint8(np.clip(gt[3]*255+.5,0,255)),color(maps['lpips'][3]),color(maps['temporal'][3]),color(maps['average'][3])]
    for i,(image,label) in enumerate(zip(images,['参考帧','LPIPS网络权重','时间网络权重','两张权重图算术平均'])):
        x=10+(i%2)*500;y=45+(i//2)*330
        d.text((x,y),label,font=font,fill='black');canvas.paste(Image.fromarray(image).resize((490,280),Image.Resampling.NEAREST),(x,y+32))
    d.text((15,720),'统一色标：浅色0（全用BasicVSR++）→ 深色1（全用Real-ESRGAN）。',font=font,fill='black')
    d.text((15,750),'所有权重均由网络预测，不使用GT；每个七帧片段内固定图块权重。',font=font,fill='black');canvas.save(path)


def main():
    out=ROOT/'unseen_evaluation';out.mkdir(exist_ok=True)
    if (out/'acceptance.json').exists():raise FileExistsError('Already evaluated; do not repeatedly tune on this check.')
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train=json.loads((ROOT/'training.json').read_text());models={}
    for name in ['lpips','temporal']:
        path=Path('checkpoints')/f'independent_{name}_router_v1.pt'
        assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==train[name]['checkpoint_sha256']
        payload=torch.load(path,map_location='cpu',weights_only=False)
        assert not set(payload['protocol']['train_scenes']+payload['protocol']['validation_scenes']) & {'akiyo','bus'}
        model=SingleMetricRouter().to(device);model.load_state_dict(payload['state_dict']);model.eval();models[name]=model
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device);gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
    evaluator=LPIPSEvaluator(device);rng=np.random.default_rng(20261221);rows=[]
    for scene in ['akiyo','bus']:
        frames=y4m_frames(Path('data/perceptual_router')/(scene+'_cif.y4m'))
        for start in [0,70,140]:
            gt=np.stack(frames[start:start+7]);low=np.stack([cv2.resize(image,(88,72),interpolation=cv2.INTER_CUBIC) for image in gt])
            for mode in ['clean','stress']:
                lr=low if mode=='clean' else stress(low,rng)
                stable=infer_basicvsr_pp(pp,lr,device);generated=infer_realesrgan(gan,lr,device,use_amp=False)
                maps=predict(models,lr,stable,generated,device)
                predictions={'basicvsr_pp':stable,'uniform50':(stable+generated)/2,
                    **{name:stable+weight[...,None]*(generated-stable) for name,weight in maps.items()}}
                for seed in [101,202,303]:
                    sw=shuffled_weights(maps['average'],seed+start)
                    predictions['shuffled_'+str(seed)]=stable+sw[...,None]*(generated-stable)
                assert np.allclose(predictions['average'],(predictions['lpips']+predictions['temporal'])/2,atol=1e-6)
                for method,pred in predictions.items():
                    values=compute_lpips_metrics(pred[:,4:-4,4:-4],gt[:,4:-4,4:-4],device,batch_size=2,evaluator=evaluator)
                    rows.append({'scene':scene,'start':start,'mode':mode,'method':method,'frames':7,'pairs':6,**values})
                np.savez_compressed(out/f'{scene}_{start}_{mode}_weights.npz',**maps)
                if start==0:save_figure(gt,maps,out/f'{scene}_{mode}_weights_zh.png',f'两个独立网络｜{scene}｜'+('正常输入' if mode=='clean' else '受损输入'))
                with (out/'rows.csv').open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                print(scene,start,mode,'evaluated',flush=True)
    aggregate=[]
    for scene in ['all','akiyo','bus']:
        for mode in ['clean','stress']:
            for method in predictions:
                group=[r for r in rows if r['mode']==mode and r['method']==method and (scene=='all' or r['scene']==scene)]
                aggregate.append({'scene':scene,'mode':mode,'method':method,'frames':len(group)*7,'pairs':len(group)*6,
                                  **{k:float(np.mean([r[k] for r in group])) for k in ['lpips','tlpips_error']}})
    with (out/'aggregate.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(aggregate[0]));writer.writeheader();writer.writerows(aggregate)
    checks=[]
    for mode in ['clean','stress']:
        get=lambda method:next(r for r in aggregate if r['scene']=='all' and r['mode']==mode and r['method']==method)
        actual=get('average')
        for baseline in ['basicvsr_pp','uniform50','shuffled_mean']:
            reference=get(baseline) if baseline!='shuffled_mean' else {k:float(np.mean([get('shuffled_'+str(seed))[k] for seed in [101,202,303]])) for k in ['lpips','tlpips_error']}
            checks.append({'mode':mode,'baseline':baseline,**{k+'_improvement_percent':100*(1-actual[k]/reference[k]) for k in ['lpips','tlpips_error']},
                           'both_better':all(actual[k]<reference[k] for k in ['lpips','tlpips_error'])})
    accepted=all(c['both_better'] for c in checks)
    per_scene=[]
    for scene in ['akiyo','bus']:
        for mode in ['clean','stress']:
            actual=next(r for r in aggregate if r['scene']==scene and r['mode']==mode and r['method']=='average')
            base=next(r for r in aggregate if r['scene']==scene and r['mode']==mode and r['method']=='basicvsr_pp')
            per_scene.append({'scene':scene,'mode':mode,**{k+'_improvement_percent':100*(1-actual[k]/base[k]) for k in ['lpips','tlpips_error']},
                              'both_better':all(actual[k]<base[k] for k in ['lpips','tlpips_error'])})
    quality_pass=accepted and all(r['both_better'] for r in per_scene)
    result={'passes_aggregate_acceptance':accepted,'passes_quality_acceptance':quality_pass,'per_scene_checks':per_scene,'checks':checks,'scenes':['akiyo','bus'],'total_frames':84,
            'checkpoints_frozen_before_evaluation':True,'no_test_gt_for_prediction':True,'average_identity_checked':True,
            'limit':'two new router-unseen scenes only; Bus public proxy was used elsewhere in the project, no broad generalization claim',
            'decision':'candidate only; no automatic replacement' if quality_pass else 'not accepted; do not replace formal system'}
    (out/'acceptance.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
