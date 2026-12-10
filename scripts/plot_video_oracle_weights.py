"""Per-video metric bars plus comparable oracle/predicted clip-constant weight maps."""
import os
os.environ.setdefault('USE_TF','0')
import csv,json
from pathlib import Path
import numpy as np,cv2,torch
from PIL import Image,ImageDraw,ImageFont
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.perceptual_metrics import LPIPSEvaluator
from vsr_project.io import read_rgb
from evaluate_complete_fusion import stress
from plot_six_way_bars import draw
from make_perceptual_weight_oracles import color
import matplotlib.pyplot as plt

ROOT=Path('results/independent_routers_v1/reds4_six_way56');OUT=ROOT/'per_video_views'
VALUES=np.array([0,.5,1],np.float32)


def render(gt,arrays,path,scene,mode):
    canvas=Image.new('RGB',(1380,1070),'white');d=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',21);small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    canvas.paste(Image.fromarray(np.uint8(gt*255+.5)).resize((280,158)),(15,12))
    for i,line in enumerate([f'REDS4 {scene}｜'+('正常输入' if mode=='clean' else '受损输入'),
            '第14–20帧片段；参考帧17。统一色标0～1，深色＝生成占比大。',
            '答案在0、0.5、1内按七帧平均LPIPS / 六对平均时间误差分别寻找。',
            '上排看真值；下排不看真值。答案平均不代表两指标共同最优。']):
        d.text((320,15+i*36),line,font=font if i==0 else small,fill='black')
    titles=['1. 最优候选LPIPS权重（答案）','2. 最优候选时间权重（答案）','3. 两张答案权重平均',
            '4. LPIPS网络预测权重','5. 时间网络预测权重','6. 两网络预测权重平均']
    for i,(title,a) in enumerate(zip(titles,arrays)):
        x=15+(i%3)*455;y=195+(i//3)*390
        d.text((x,y),title,font=font,fill='black')
        d.text((x,y+30),f'平均 {a.mean():.3f}；非零 {100*(a>0).mean():.1f}%',font=small,fill='#444444')
        canvas.paste(Image.fromarray(color(a)).resize((440,248),Image.Resampling.NEAREST),(x,y+62))
    gradient=np.broadcast_to(color(np.linspace(0,1,640)[None]),(18,640,3)).copy();canvas.paste(Image.fromarray(gradient),(360,982))
    for v in [0,.25,.5,.75,1]:d.text((355+int(v*640),1010),str(v),font=small,fill='black')
    d.text((15,1042),'每格约64像素；图块候选最优不等于整帧或全视频最优，GT答案不可用于实际部署。',font=small,fill='#444444')
    canvas.save(path)


def main():
    OUT.mkdir(exist_ok=True);(OUT/'bars').mkdir(exist_ok=True);(OUT/'weights').mkdir(exist_ok=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False})
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device);gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
    evaluator=LPIPSEvaluator(device)
    with (ROOT/'aggregate.csv').open(encoding='utf-8-sig') as stream:metrics=list(csv.DictReader(stream))
    results=[]
    for scene in ['000','011','015','020']:
        paths=sorted((Path('data/REDS4/GT')/scene).glob('*.png'));lows=sorted((Path('data/REDS4/sharp_bicubic')/scene).glob('*.png'))
        gt=np.stack([read_rgb(p) for p in paths[14:21]]);clean=np.stack([read_rgb(p) for p in lows[14:21]])
        for mode in ['clean','stress']:
            subset=[r for r in metrics if r['scene']==scene and r['mode']==mode]
            draw(subset,OUT/'bars'/f'{scene}_{mode}.png',f'REDS4 {scene} 单视频｜'+('正常输入' if mode=='clean' else '受损输入'),
                 '本视频第14–27帧平均：每组14帧、12相邻对；下图为第17帧代表图。',[(f'仅视频{scene}；参考帧17',gt[3])])
            lr=clean if mode=='clean' else stress(clean,np.random.default_rng(20261206+int(scene)))
            s=infer_basicvsr_pp(pp,lr,device);g=infer_realesrgan(gan,lr,device,use_amp=False)
            h,w=gt.shape[1:3];ys=np.linspace(0,h,int(np.ceil(h/64))+1,dtype=int);xs=np.linspace(0,w,int(np.ceil(w/64))+1,dtype=int)
            groups={};shape=(len(ys)-1,len(xs)-1)
            for iy in range(shape[0]):
                for ix in range(shape[1]):
                    y0,y1=ys[iy:iy+2];x0,x1=xs[ix:ix+2];y0=max(4,y0);y1=min(h-4,y1);x0=max(4,x0);x1=min(w-4,x1)
                    groups.setdefault((y1-y0,x1-x0),[]).append((iy,ix,y0,y1,x0,x1))
            scores=np.zeros((2,3,*shape),np.float64)
            for positions in groups.values():
                patches=lambda seq:np.stack([seq[:,y0:y1,x0:x1] for _,_,y0,y1,x0,x1 in positions])
                a,b,t=patches(s),patches(g),patches(gt)
                flatten=lambda z:z.reshape(-1,*z.shape[2:])
                gt_change=evaluator.pairwise(flatten(t[:,1:]),flatten(t[:,:-1])).reshape(len(t),6)
                for j,weight in enumerate(VALUES):
                    pred=a+weight*(b-a)
                    spatial=evaluator.pairwise(flatten(pred),flatten(t)).reshape(len(t),7).mean(axis=1)
                    temporal=np.abs(evaluator.pairwise(flatten(pred[:,1:]),flatten(pred[:,:-1])).reshape(len(t),6)-gt_change).mean(axis=1)
                    for k,(iy,ix,*_) in enumerate(positions):scores[:,j,iy,ix]=[spatial[k],temporal[k]]
            indices=np.argmin(scores,axis=1);answers=VALUES[indices]
            assert np.all(np.take_along_axis(scores,indices[:,None],axis=1)[:,0]<=scores[:,0]+1e-10)
            cached=np.load(ROOT/'weights'/f'{scene}_14_{mode}.npz');predicted=[]
            for name in ['lpips','temporal','average']:
                grid=np.zeros(shape,np.float32)
                for iy in range(shape[0]):
                    for ix in range(shape[1]):grid[iy,ix]=cached[name][3,ys[iy]:ys[iy+1],xs[ix]:xs[ix+1]].mean()
                predicted.append(grid)
            assert np.allclose(predicted[2],(predicted[0]+predicted[1])/2)
            answer_mean=(answers[0]+answers[1])/2
            arrays=[answers[0],answers[1],answer_mean,*predicted]
            render(gt[3],arrays,OUT/'weights'/f'{scene}_{mode}.png',scene,mode)
            np.savez_compressed(OUT/'weights'/f'{scene}_{mode}.npz',scores=scores,candidates=VALUES,
                oracle_lpips=answers[0],oracle_temporal=answers[1],oracle_average=answer_mean,
                predicted_lpips=predicted[0],predicted_temporal=predicted[1],predicted_average=predicted[2],ys=ys,xs=xs)
            results.append({'video':scene,'condition':mode,'bar_frames':[14,27],'weight_clip':[14,20],'reference_frame':17,
                            'oracle_mean_lpips':float(answers[0].mean()),'oracle_mean_temporal':float(answers[1].mean()),
                            'predicted_mean_lpips':float(predicted[0].mean()),'predicted_mean_temporal':float(predicted[1].mean())})
            (OUT/'progress.json').write_text(json.dumps(results,indent=2))
            print(scene,mode,'per-video bars and oracle comparison complete',flush=True)
    (OUT/'verification.json').write_text(json.dumps({'complete':True,'videos':['000','011','015','020'],
        'bar_figures':8,'weight_figures':8,'oracle_candidates':VALUES.tolist(),'oracle_uses_gt':True,
        'no_training':True,'same_grid_as_network':True,'oracle_average_is_not_joint_optimum':True},indent=2))


if __name__=='__main__':main()
