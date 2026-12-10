"""Display the first two training crops and labels from existing caches; no inference/training."""
import os
os.environ.setdefault('MPLCONFIGDIR', 'tmp/matplotlib')
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path('results/dense_reds_v1')
    out=root/'training_samples';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False})
    # Fixed order, no selection based on model performance.
    files=[root/'cache/train_001_0.npz',root/'cache/train_009_0.npz']
    metadata=[]
    weights=np.linspace(0,1,11,dtype=np.float32)
    for path in files:
        with np.load(path) as archive:
            d={k:archive[k] for k in archive.files}
        score=d['scores'];answer=weights[score.argmin(1)]
        # These targets were trained through gains for all eleven candidates,
        # not direct regression of this displayed argmin weight.
        recovered=weights[d['gains'].astype(np.float32).argmax(1)]
        uncertain=score.min(1)<score[:,0]-1e-4
        scene=str(d['scene']);start=int(d['start']);x,y=d['crop_xy'].tolist()
        fig,axes=plt.subplots(2,4,figsize=(14,8.3))
        images=[d['gt'][3],d['stable'][3],d['generated'][3],d['low'][3],
                answer[0],answer[1],answer.mean(0),uncertain.any(0)]
        names=['GT真值','BasicVSR++输出','Real-ESRGAN输出','LR输入（64×64）',
               'GT监督：LPIPS候选最优权重','GT监督：时间候选最优权重',
               '两答案平均（非共同最优）','可改善区域（任一指标）']
        for i,(ax,image,label) in enumerate(zip(axes.flat,images,names)):
            if i<4:ax.imshow(np.clip(image,0,1),interpolation='nearest')
            else:ax.imshow(image,cmap='Blues',vmin=0,vmax=1,interpolation='nearest')
            ax.set_title(label,fontsize=12);ax.axis('off')
        fig.suptitle(f'实际训练样本｜REDS {scene}｜第{start}–{start+6}帧｜展示第{start+3}帧\n'
                     f'LR裁剪左上角({x},{y})；64×64 → 256×256；两张答案由七帧/六相邻对聚合',fontsize=15)
        fig.subplots_adjust(top=.83,bottom=.13,left=.02,right=.96,wspace=.12,hspace=.2)
        colorax=fig.add_axes([.3,.08,.4,.018])
        fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,1),cmap='Blues'),cax=colorax,orientation='horizontal')
        fig.text(.5,.02,'权重0：BasicVSR++；1：Real-ESRGAN。候选0:0.1:1；LPIPS为邻域特征距离图。\n'
                 '这些是训练GT候选答案，不是网络预测；区域阈值为局部指标改善>0.0001。',ha='center',fontsize=10)
        fig.savefig(out/f'{scene}_crop0_targets.png',dpi=150);plt.close(fig)
        metadata.append({'source':str(path),'scene':scene,'start':start,'crop_xy':[x,y],
            'mean_target_weights':answer.mean((1,2)).tolist(),
            'improvable_fraction_each':uncertain.mean((1,2)).tolist(),
            'score_argmin_vs_float16_gain_argmax_agreement':(answer==recovered).mean((1,2)).tolist()})
    (out/'samples.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
