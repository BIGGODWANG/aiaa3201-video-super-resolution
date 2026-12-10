"""Summarize new face/text/texture clips and update only wild-related report content."""
import argparse,json,re,hashlib,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path('tmp/matplotlib_wild_refresh').resolve()))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2


def replace_section(text,start,end,new):
    a=text.index(start);b=text.index(end,a);return text[:a]+new+text[b:]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--update-report',action='store_true');args=parser.parse_args()
    root=Path('results/wild_refresh');ids=['selfie','keyboard','plant'];meta={i:json.loads((root/i/'manifest.json').read_text()) for i in ids}
    assert all(m['complete'] for m in meta.values()) and sum(m['frames'] for m in meta.values())==998
    sources={r['id']:r for r in json.loads((root/'sources.json').read_text())}
    assert all(meta[i]['source_sha256']==sources[i]['sha256'] for i in ids)
    assert meta['keyboard']['rotation_ccw_degrees']==90 and meta['keyboard']['output_size']==[1280,720]
    checks=json.loads((root/'decode_checks.json').read_text());assert len(checks)==42 and all(c['ok'] for c in checks)
    summary={}
    for i,m in meta.items():
        assert hashlib.sha256(Path(m['source']).read_bytes()).hexdigest()==m['source_sha256']
        rows=m['coverage'];assert max(r['protected_max_abs_error'] for r in rows)==0
        summary[i]={'frames':m['frames'],'seconds':m['seconds'],**{k:float(np.mean([r[k] for r in rows])) for k in ['weight','protected','texture','text','face','person','fusion_stable_mae']},
                    'face_detected_frames':sum(r['face']>0 for r in rows),'text_detected_frames':sum(r['text']>0 for r in rows),
                    'max_protected_change':0,'source_sha256':m['source_sha256']}
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    plt.rcParams.update({'font.size':7.5,'pdf.fonttype':42})
    methods=['original_observation','bicubic','basicvsr_pp','realesrgan','full_system'];titles=['Observation (not GT)','Bicubic','BasicVSR++','Real-ESRGAN','Full system']
    crops={'selfie':(420,100),'keyboard':(430,190),'plant':(480,210)}
    fig,axes=plt.subplots(3,5,figsize=(7.2,2.65))
    for r,i in enumerate(ids):
        x,y=crops[i]
        for c,(method,title) in enumerate(zip(methods,titles)):
            bgr=cv2.imread(str(root/i/f'center_{method}.png'));assert bgr is not None
            axes[r,c].imshow(cv2.cvtColor(bgr[y:y+180,x:x+320],cv2.COLOR_BGR2RGB));axes[r,c].set_xticks([]);axes[r,c].set_yticks([])
            for spine in axes[r,c].spines.values():spine.set_visible(False)
            if r==0:axes[r,c].set_title(title,fontsize=7)
        axes[r,0].set_ylabel(i,fontsize=7)
    fig.subplots_adjust(wspace=.02,hspace=.06)
    fig.savefig(root/'wild_cases.pdf',dpi=300,bbox_inches='tight',pad_inches=.03);fig.savefig(root/'wild_cases.png',dpi=230,bbox_inches='tight',pad_inches=.03);plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(7.2,4.4))
    for r,i in enumerate(ids):
        rgb=cv2.cvtColor(cv2.imread(str(root/i/'center_basicvsr_pp.png')),cv2.COLOR_BGR2RGB)
        mask=cv2.imread(str(root/i/'center_map_protected.png'),0)>127
        overlay=rgb.copy();overlay[mask]=np.uint8(overlay[mask]*.45+np.array([255,40,40])*.55)
        axes[r,0].imshow(overlay);axes[r,0].set_title(i+': detected protection')
        for c,key in enumerate(['text','weight'],1):
            values=cv2.imread(str(root/i/f'center_map_{key}.png'),0)/255
            im=axes[r,c].imshow(values,vmin=0,vmax=1 if key=='text' else .25,cmap='magma')
            axes[r,c].set_title('Text detector mask' if key=='text' else 'GAN weight (0--0.25)');fig.colorbar(im,ax=axes[r,c],fraction=.035,pad=.015)
        for ax in axes[r]:ax.set_axis_off()
    fig.tight_layout();fig.savefig(root/'wild_protection.pdf',dpi=300,bbox_inches='tight');fig.savefig(root/'wild_protection.png',dpi=200,bbox_inches='tight');plt.close(fig)
    if not args.update_report:print(json.dumps(summary,indent=2));return
    Path('results/wild_active.json').write_text(json.dumps({'root':str(root),'ids':ids,'frames':998,'night_clips':'archived; retained as failure evidence, not active showcase'},indent=2))
    face=summary['selfie'];keyboard=summary['keyboard'];plant=summary['plant']
    for lang in ['en','zh']:
        path=Path('report/main.tex' if lang=='en' else 'report/main_zh.tex');text=path.read_text(encoding='utf-8')
        related_start=r'\section{Related Work}' if lang=='en' else r'\section{相关工作}'
        related_end=r'\section{Method}' if lang=='en' else r'\section{方法}'
        old_related=text[text.index(related_start):text.index(related_end)]
        if lang=='en':
            section=rf'''\section{{Wild-Video Evaluation}}
\begin{{figure*}}[t]\centering\includegraphics[width=.98\textwidth]{{../results/wild_refresh/wild_cases.pdf}}\caption{{Corresponding crops of selfie hair, keyboard characters and plant texture. The first column shows the original camera observation for visual context, not GT; the remaining columns reconstruct the same $320\times180$ inputs at $4\times$ scale.}}\label{{fig:wild}}\end{{figure*}}

We evaluate three team-recorded clips showing a face, keyboard text and plant texture, covering 998 frames (33.27\,s) at 30\,fps. To control inference cost, each frame is downsampled to $320\times180$ with its aspect ratio retained, then reconstructed at $1280\times720$ by all four methods. This evaluates $4\times$ reconstruction of the downsampled inputs. The original camera frames provide visual context, not paired HR targets for these real observations. Model and gate parameters remain frozen; inference emits seven frames per block with neighboring context and continuous fusion state.

In the selfie, face detection is nonempty in {face['face_detected_frames']}/{face['frames']} frames; mean detected protection covers {face['protected']*100:.2f}\% of pixels. Keyboard text detection is nonempty in {keyboard['text_detected_frames']}/{keyboard['frames']} frames. These are detection-presence counts, not recall or recognition accuracy. Mean GAN weights for selfie/keyboard/plant are {face['weight']*100:.3f}\%/{keyboard['weight']*100:.3f}\%/{plant['weight']*100:.3f}\%. All detected protected pixels match BasicVSR++ exactly before encoding.

Figure~\ref{{fig:wild}} shows ripple artifacts in hair and leaves inherited from BasicVSR++. Real-ESRGAN appears smoother on the plant, but smoothness alone does not establish more accurate texture recovery. The zero GAN weights on the selfie and keyboard show that routing selects the backbone throughout these clips; the plant weight is also small. The real-input results therefore demonstrate conservative routing and enforcement of detected protection, rather than a clear perceptual improvement from fusion. Protection prevents generative changes in detected regions but cannot correct backbone errors. Without matched, unblurred HR targets, this evaluation supports qualitative analysis rather than paired reconstruction accuracy. Downsampling also removes camera detail, limiting extrapolation to enhancement at the original capture resolution.

'''
            text=replace_section(text,r'\section{Wild-Video Evaluation}',r'\section{Limitations and Reproducibility}',section)
            text=text.replace('Six team-recorded night clips demonstrate conservative behavior without establishing recovery accuracy.','Three team-recorded face, keyboard and plant clips expose real-input limitations without establishing recovery accuracy.')
            text=text.replace('six team-recorded phone clips','three team-recorded phone clips').replace('six real night clips','three real phone clips')
        else:
            section=rf'''\section{{真实视频评估}}
我们使用自拍、键盘和植物三段团队自录视频，分别考察人脸、文字和自然纹理，共998帧、33.27秒，帧率为30\,fps。为控制推理开销，先保持宽高比将每帧缩小至$320\times180$，再由四种方法重建为$1280\times720$。因此，本实验考察缩小后输入的$4\times$重建；原始拍摄帧仅提供视觉参照，不作为真实观测的配对高清真值。模型和门控参数保持冻结，每次输出七帧并使用相邻上下文，融合状态跨块连续。

自拍视频中，{face['face_detected_frames']}/{face['frames']}帧出现人脸检测，保护区平均覆盖{face['protected']*100:.2f}\%像素；键盘{keyboard['text_detected_frames']}/{keyboard['frames']}帧出现文字检测。这是检测出现次数，不是召回率或识别正确率。自拍／键盘／植物的平均生成权重为{face['weight']*100:.3f}\%／{keyboard['weight']*100:.3f}\%／{plant['weight']*100:.3f}\%。所有检测保护像素编码前与BasicVSR++完全一致。

图~\ref{{fig:wild}}显示，头发和叶片中仍存在BasicVSR++产生的波纹伪影。Real-ESRGAN在植物区域看起来更平滑，但平滑程度本身不能证明纹理恢复更准确。自拍和键盘的生成权重为零，说明路由在这两段视频中始终选择骨干；植物的生成权重也很小。因此，真实视频实验主要验证了路由的保守行为与检测保护约束，尚未体现融合带来的明确感知改善。保护机制能够阻止生成专家改动已检测区域，却不能修正骨干自身的错误。由于缺少配对的未模糊高清真值，本节仅进行定性分析，不报告成对重建准确率。输入缩小还会丢失原始拍摄细节，因而结果不能直接外推到原始拍摄分辨率下的增强效果。

\begin{{figure}}[htbp]\centering\includegraphics[width=.98\linewidth]{{../results/wild_refresh/wild_cases.pdf}}\caption{{自拍视频头发、键盘字符和植物纹理的同位置裁剪。第一列为原始拍摄观测，仅作视觉参照，不是GT；后四列使用相同的$320\times180$输入进行$4\times$重建。}}\label{{fig:wild}}\end{{figure}}

'''
            text=replace_section(text,r'\section{真实视频评估}',r'\section{局限与可复现性}',section)
            text=text.replace('六段自录夜景','三段自拍／键盘／植物素材').replace('六段团队自录手机视频','三段团队自录手机视频').replace('六段真实夜景','三段真实自录视频')
            text=text.replace('2026年12月8日','2026年12月9日')
        assert old_related==text[text.index(related_start):text.index(related_end)]
        path.write_text(text,encoding='utf-8')
    path=Path('report/evidence_zh.tex');text=path.read_text(encoding='utf-8')
    text=text.replace(r'\evidenceimage{1}{failure_phone}',r'\begin{center}\includegraphics[width=.95\linewidth]{../results/wild_refresh/wild_cases.pdf}\end{center}')
    start='phone02第一列是原始手机观测';end=r'\clearpage'
    if start in text:
        a=text.index(start);b=text.index(end,a)
        text=text[:a]+'新增自拍视频、键盘与植物对比的第一列是拍摄观测，不是GT。键盘已统一逆时针旋转90度。新素材更适合检查脸、字符与纹理，但头发仍有骨干波纹；保护不等于恢复正确。原夜景退出主展示，保留为历史失败记录。输入仍先缩小再做4倍超分，因此不能宣称输出胜过原片。\n\n'+text[b:]
    path.write_text(text,encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
