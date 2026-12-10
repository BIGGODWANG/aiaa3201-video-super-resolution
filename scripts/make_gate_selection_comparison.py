"""GT-opportunity versus deployed selection, fixed REDS4 000/17, clean and stress."""
import os
os.environ.setdefault('USE_TF','0')
import hashlib,json,csv
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.semantic_regions import SemanticRegions
from vsr_project.uncertainty_fusion import CalibratedFusion
from vsr_project.io import read_rgb
from evaluate_complete_fusion import stress
from diagnose_fusion_oracle import oracle_weights,mix

ROOT=Path('results/part3_complete/gate_audit_heldout56')
OUT=ROOT/'selection_comparison'
PALETTE={'green':(48,163,96),'red':(217,73,69),'blue':(53,116,217),
         'purple':(155,83,184),'yellow':(235,187,62),'gray':(220,222,225)}


def mask_image(shape, layers):
    rgb=np.full((*shape,3),PALETTE['gray'],np.uint8)
    for mask,color in layers:rgb[mask]=PALETTE[color]
    return rgb


def overview(images,titles,legends,path,condition):
    font_path='C:/Windows/Fonts/msyh.ttc'
    font=ImageFont.truetype(font_path,22)
    small=ImageFont.truetype(font_path,17)
    header=ImageFont.truetype(font_path,29)
    width,height=660,464
    canvas=Image.new('RGB',(width*2+30,height*3+126),'white')
    draw=ImageDraw.Draw(canvas)
    draw.text((20,12),f'应该选哪里 vs 实际选哪里｜REDS4 000/17｜{condition}',font=header,fill='#111111')
    draw.text((20,56),'“应该选”指：看真值后，存在某个混合比例可降低该像素的RGB误差。',font=small,fill='#444444')
    for i,(rgb,title,legend) in enumerate(zip(images,titles,legends)):
        x=15+(i%2)*width;y=100+(i//2)*height
        draw.text((x,y),title,font=font,fill='#111111')
        im=Image.fromarray(rgb).resize((640,360),Image.Resampling.NEAREST)
        canvas.paste(im,(x,y+38))
        for j,line in enumerate(legend):draw.text((x,y+406+23*j),line,font=small,fill='#333333')
    canvas.save(path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    audit=json.loads((ROOT/'protocol.json').read_text())
    gate=Path('checkpoints/calibrated_risk_gate_v2.pt')
    sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
    assert sha(gate)==audit['gate_sha256']
    torch.set_num_threads(4);cv2.setNumThreads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device)
    gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
    fuser=CalibratedFusion(gate,device,SemanticRegions(device))
    low_paths=sorted(Path('data/REDS4/sharp_bicubic/000').glob('*.png'))[14:21]
    high_paths=sorted(Path('data/REDS4/GT/000').glob('*.png'))[14:21]
    clean=np.stack([read_rgb(p) for p in low_paths])
    target=read_rgb(high_paths[3])
    summaries={}
    for mode in ['clean','stress']:
        low=clean if mode=='clean' else stress(clean,np.random.default_rng(20261206))
        stable=infer_basicvsr_pp(pp,low,device)
        generated=infer_realesrgan(gan,low,device,use_amp=False)
        prev,previous_weight=None,None
        for i in range(4):
            full,maps=fuser.frame(low[i],stable[i],generated[i],prev,previous_weight)
            prev,previous_weight=low[i],maps['weight']
        s,g=stable[3],generated[3]
        alpha=oracle_weights(s,g,target)
        ideal=mix(s,g,alpha)
        error=lambda x:np.mean((x.astype(np.float64)-target)**2,-1)
        before=error(s);oracle_gain=before-error(ideal);actual_gain=before-error(full)
        opportunity=oracle_gain>1e-12
        selected=maps['weight']>0
        allowed=maps['eligible']>0
        valid=np.zeros(selected.shape,bool);valid[4:-4,4:-4]=True
        tp=selected&opportunity;fp=selected&~opportunity
        missed=~selected&opportunity&allowed
        excluded=~selected&opportunity&~allowed
        green=selected&(actual_gain>1e-12)
        red=selected&(actual_gain< -1e-12)
        neutral=selected&~green&~red
        assert np.all((tp.astype(int)+fp+missed+excluded)[selected|opportunity]==1)
        previous=cv2.cvtColor(cv2.imread(str(ROOT/'centers'/mode/'000/00000017_selection.png')),cv2.COLOR_BGR2RGB)
        expected=np.full_like(previous,210)
        expected[green]=[70,170,70];expected[red]=[210,65,65];expected[neutral]=[235,190,70]
        assert np.array_equal(previous,expected),'Selected-frame result does not match previous audit.'
        masks={'opportunity':opportunity,'allowed':allowed,'selected':selected,
               'selected_with_opportunity':tp,'selected_without_opportunity':fp,
               'missed_allowed':missed,'excluded_by_policy':excluded,
               'actual_improved':green,'actual_worsened':red,'actual_neutral':neutral}
        n=int(valid.sum());stats={'valid_pixels':n}
        for name,mask in masks.items():
            stats[name+'_pixels']=int((mask&valid).sum())
            stats[name+'_percent']=100*stats[name+'_pixels']/n
        stats['precision_for_existence_of_beneficial_weight']=int((tp&valid).sum())/max(int((selected&valid).sum()),1)
        stats['actual_improved_fraction_selected']=int((green&valid).sum())/max(int((selected&valid).sum()),1)
        summaries[mode]=stats
        raw={'01_ground_truth':np.uint8(np.clip(target*255+.5,0,255)),
             '02_gt_opportunity':mask_image(selected.shape,[(opportunity,'green')]),
             '03_opportunity_and_policy':mask_image(selected.shape,[(opportunity&allowed,'green'),(opportunity&~allowed,'purple')]),
             '04_actual_selection':mask_image(selected.shape,[(selected,'blue')]),
             '05_selection_overlap':mask_image(selected.shape,[(tp,'green'),(fp,'red'),(missed,'blue'),(excluded,'purple')]),
             '06_actual_effect':mask_image(selected.shape,[(green,'green'),(red,'red'),(neutral,'yellow')])}
        dest=OUT/mode;dest.mkdir(exist_ok=True)
        for name,rgb in raw.items():Image.fromarray(rgb).save(dest/(name+'.png'))
        np.savez_compressed(dest/'diagnostic_maps.npz',**masks,weight=maps['weight'],
                            oracle_gain=oracle_gain.astype(np.float32),actual_gain=actual_gain.astype(np.float32))
        titles=['① 原始高清真值：定位场景','② 应选参照：存在有益混合比例',
                '③ 有益机会与系统区域限制','④ 门控实际选择：权重大于零',
                '⑤ 应选与实际的差别','⑥ 实际选中后，究竟变好还是变差？']
        legends=[['仅作事后分析；真值没有输入门控。'],
                 ['绿色：有机会改善；灰色：没有可改善的比例。','它不知道实际门控能否找到合适比例。'],
                 ['绿色：允许融合且有机会；紫色：有机会但规则禁止。','规则包括语义纹理范围和检测保护区。'],
                 ['蓝色：实际选中；灰色：未选中。','权重很小也算选中，不代表明显改变画面。'],
                 ['绿：选中且有机会；红：选中但没有机会。','蓝：规则允许但漏选；紫：规则禁止，单独标出。'],
                 ['绿：误差下降；红：误差上升；黄：几乎不变。','即使⑤是绿色，比例不合适，⑥仍可能是红色。']]
        overview(list(raw.values()),titles,legends,OUT/(mode+'_comparison_zh.png'),
                 '正常输入' if mode=='clean' else '受损输入')
        print(mode,json.dumps(stats),flush=True)
    (OUT/'summary.json').write_text(json.dumps(summaries,indent=2))
    (OUT/'verification.json').write_text(json.dumps({'complete':True,'sequence':'000','target_frame':17,
        'context_frames':[14,20],'gate_hash_unchanged':sha(gate)==audit['gate_sha256'],
        'exact_match_to_previous_effect_maps':True,'scoring_border':4,
        'oracle_definition':'any scalar RGB-shared convex mixture with MSE improvement >1e-12',
        'limitations':'single fixed frame per condition; pixel MSE opportunity only, not perceptual/temporal or deployable ground truth segmentation',
        'training_performed':False},indent=2))


if __name__=='__main__':main()
