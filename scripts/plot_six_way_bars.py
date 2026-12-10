"""Six-way horizontal metric bars with explicit source clips and representative frames."""
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path('tmp/mpl_sixway_bars').resolve()))
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_perceptual_router import y4m_frames

ROOT=Path('results/independent_routers_v1/six_way_report');OUT=ROOT/'bars'
METHODS=['basicvsr_pp','uniform50','realesrgan','lpips','temporal','average']
LABELS=['1 纯BasicVSR++','2 全图固定0.5','3 纯Real-ESRGAN','4 LPIPS网络','5 时间LPIPS网络','6 双网络均值']
COLORS=['#8795a5','#bfab79','#ab7777','#73a1c3','#849d7b','#957cad']


def draw(rows,path,title,subtitle,images):
    ordered=[next(r for r in rows if r['method']==m) for m in METHODS]
    fig,axes=plt.subplots(2,2,figsize=(13.2,11.3))
    fig.suptitle(title,fontsize=17,y=.98)
    fig.text(.5,.941,subtitle,ha='center',fontsize=11)
    for i,(name,image) in enumerate(images):
        if len(images)==1:x=.42
        else:x=.29+i*.28
        a=fig.add_axes([x,.772,.16,.145]);a.imshow(image);a.axis('off');a.set_title(name,fontsize=10,pad=3)
    for ax,key,label in zip(axes.flat,['psnr','ssim','lpips','tlpips_error'],['PSNR ↑ 越高越好（dB）','SSIM ↑ 越高越好','LPIPS ↓ 越低越好','时间LPIPS误差 ↓ 越低越好']):
        values=[float(r[key]) for r in ordered]
        ax.barh(LABELS,values,color=COLORS,height=.65);ax.invert_yaxis()
        ax.set_title(label,fontsize=13,pad=10);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
        limit=max(values)*1.24 if max(values)>0 else 1
        ax.set_xlim(0,limit)
        for i,value in enumerate(values):
            ax.text(value+limit*.012,i,f'{value:.3f}' if key=='psnr' else f'{value:.5f}',va='center',fontsize=10)
    fig.subplots_adjust(left=.18,right=.97,bottom=.085,top=.715,wspace=.72,hspace=.34)
    fig.text(.03,.025,'每组相同输入与GT；×4、RGB、HR裁边4像素。时间误差只统计七帧块内相邻对；条形长度从0开始。',fontsize=10)
    fig.savefig(path,dpi=150);plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True);(OUT/'clips').mkdir(exist_ok=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'font.size':10})
    with (ROOT/'aggregate.csv').open(encoding='utf-8-sig') as f:aggregate=list(csv.DictReader(f))
    with (ROOT/'per_clip_metrics.csv').open(encoding='utf-8-sig') as f:clips=list(csv.DictReader(f))
    references={}
    for scene in ['akiyo','bus']:
        frames=y4m_frames(Path('data/perceptual_router')/(scene+'_cif.y4m'))
        for start in [0,70,140]:references[scene,start]=frames[start+3]
    for mode in ['clean','stress']:
        condition='正常输入' if mode=='clean' else '受损输入'
        for scene in ['all','akiyo','bus']:
            subset=[r for r in aggregate if r['scene']==scene and r['mode']==mode]
            if scene=='all':
                title=f'补充检查（非课程数据）｜Akiyo＋Bus｜{condition}'
                subtitle='每视频取第0–6、70–76、140–146帧；每组共42帧、36个相邻对。不是单张图片的成绩。'
                images=[(f'{s} 第3帧（代表帧）',references[s,0]) for s in ['akiyo','bus']]
            else:
                title=f'补充检查（非课程数据）｜{scene} 三片段汇总｜{condition}'
                subtitle='第0–6、70–76、140–146帧；每组21帧、18个相邻对。下方只展示一张代表帧。'
                images=[(f'{scene} 第3帧（代表帧）',references[scene,0])]
            draw(subset,OUT/f'{scene}_{mode}.png',title,subtitle,images)
        for scene in ['akiyo','bus']:
            for start in [0,70,140]:
                subset=[r for r in clips if r['scene']==scene and r['mode']==mode and int(r['start'])==start]
                draw(subset,OUT/'clips'/f'{scene}_{start}_{mode}.png',f'补充检查（非课程数据）｜{scene} 第{start}–{start+6}帧｜{condition}',
                     f'同一七帧片段平均成绩，6个相邻对；参考原片352×288 → 模型输入88×72 → 输出352×288。',
                     [(f'对应片段中心参考帧：{start+3}',references[scene,start])])
    print('18 bar charts created with source thumbnails and explicit frame ranges.')


if __name__=='__main__':main()
