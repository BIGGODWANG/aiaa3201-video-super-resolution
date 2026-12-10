"""Summarize the frozen held-out experiment without hiding backbone/fusion trade-offs."""
import argparse,csv,json
from pathlib import Path
import cv2,numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results/part3_complete/reds4_heldout_v2'))
    args=parser.parse_args();root=args.root
    protocol=json.loads((root/'protocol.json').read_text());assert protocol['complete']
    rows=list(csv.DictReader((root/'rows.csv').open()));aggregate=list(csv.DictReader((root/'aggregate.csv').open()))
    lookup={(r['mode'],r['method']):r for r in aggregate};rng=np.random.default_rng(891)
    changes=[]
    for mode in ['clean','stress']:
        full=lookup[mode,'full_system']
        for baseline in ['old_hybrid','basicvsr_pp']:
            ref=lookup[mode,baseline]
            selected={(r['sequence'],r['start_frame']):r for r in rows if r['mode']==mode and r['method']=='full_system'}
            baselines={(r['sequence'],r['start_frame']):r for r in rows if r['mode']==mode and r['method']==baseline}
            delta=np.array([float(selected[k]['lpips'])-float(baselines[k]['lpips']) for k in selected])
            samples=delta[rng.integers(0,len(delta),(5000,len(delta)))].mean(1)
            changes.append({'mode':mode,'baseline':baseline,'psnr_delta_db':float(full['psnr'])-float(ref['psnr']),
                 'lpips_reduction_percent':100*(1-float(full['lpips'])/float(ref['lpips'])),
                 'tlpips_error_reduction_percent':100*(1-float(full['tlpips_error'])/float(ref['tlpips_error'])),
                 'lpips_delta_clip_bootstrap_95ci':np.quantile(samples,[.025,.975]).tolist(),
                 'warning':'Only 8 seven-frame blocks per condition; exploratory precision is limited.'})
    (root/'comparisons.json').write_text(json.dumps(changes,indent=2))
    print(json.dumps(changes,indent=2),flush=True)
    names={'basicvsr':'BasicVSR','old_hybrid':'Original hybrid','basicvsr_pp':'BasicVSR++','realesrgan':'Real-ESRGAN',
           'uniform_pp_gan':'Uniform 50\\%','learned_no_semantic':'No semantic gate','learned_no_temporal':'No weight smoothing','full_system':'Full system'}
    lines=[r'\begin{table*}[t]',r'\centering',
      r'\caption{New Part 3 held-out check: REDS4 frames 14--27 of each sequence, 56 frames per condition. RGB, four-pixel crop. Stress adds blur $\sigma=0.8$, Gaussian noise $8/255$, JPEG quality 70. Temporal errors exclude chunk boundaries. These are not the earlier full-400-frame results.}',
      r'\label{tab:complete}',r'\small',r'\begin{tabular}{lrrrrrr}',r'\toprule',
      r' & \multicolumn{3}{c}{Official clean inputs} & \multicolumn{3}{c}{Fixed synthetic stress inputs}\\',
      r'Method & PSNR$\uparrow$ & LPIPS$\downarrow$ & tLPIPS error$\downarrow$ & PSNR$\uparrow$ & LPIPS$\downarrow$ & tLPIPS error$\downarrow$\\',r'\midrule']
    for method in names:
        values=[]
        for mode in ['clean','stress']:
            r=lookup[mode,method];values += [f"{float(r['psnr']):.3f}",f"{float(r['lpips']):.4f}",f"{float(r['tlpips_error']):.4f}"]
        lines.append(names[method]+' & '+' & '.join(values)+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table*}']
    Path('report/generated/complete_fusion_table.tex').write_text('\n'.join(lines)+'\n')
    # Every sequence is shown, rather than selecting examples using GT quality.
    for mode in ['clean','stress']:
        for sequence in protocol['sequences']:
            folder=root/'demos'/mode/sequence
            labels=['gt','basicvsr_pp','realesrgan','full_system','map_protected','map_weight']
            panels=[]
            for name in labels:
                image=cv2.imread(str(folder/f'{name}_center.png'))
                if image is None:raise ValueError(folder/name)
                display_name=name
                if name=='map_weight':
                    image=cv2.applyColorMap(np.uint8(np.clip(image[...,0].astype(np.float32)*20,0,255)),cv2.COLORMAP_TURBO)
                    display_name='weight (display x20, clipped)'
                image=cv2.resize(image,(512,288),interpolation=cv2.INTER_AREA)
                panel=np.zeros((320,512,3),np.uint8);panel[32:]=image
                cv2.putText(panel,display_name,(10,23),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA);panels.append(panel)
            grid=np.vstack([np.hstack(panels[:3]),np.hstack(panels[3:])])
            cv2.imwrite(str(folder/'review_center.png'),grid)
            methods=['basicvsr','basicvsr_pp','realesrgan','full_system','map_protected','map_weight']
            frames={}
            for method in methods:
                c=cv2.VideoCapture(str(folder/f'{method}.mp4'));items=[]
                while True:
                    ok,f=c.read()
                    if not ok:break
                    if method=='map_weight':
                        f=cv2.applyColorMap(np.uint8(np.clip(f[...,0].astype(np.float32)*20,0,255)),cv2.COLORMAP_TURBO)
                    items.append(cv2.resize(f,(512,288)))
                c.release();assert len(items)==7;frames[method]=items
            writer=cv2.VideoWriter(str(folder/'review_slow.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),24,(1536,680))
            assert writer.isOpened()
            for cycle in range(3):
                for index in range(7):
                    panes=[]
                    for method in methods:
                        pane=np.zeros((320,512,3),np.uint8);pane[32:]=frames[method][index]
                        title='weight (display x20, clipped)' if method=='map_weight' else method
                        cv2.putText(pane,title,(10,23),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA);panes.append(pane)
                    view=np.zeros((680,1536,3),np.uint8);view[40:]=np.vstack([np.hstack(panes[:3]),np.hstack(panes[3:])])
                    cv2.putText(view,f'{mode}/{sequence} | frame {index+1}/7 | loop {cycle+1}/3 | held frames, no interpolation',
                                (10,27),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),1,cv2.LINE_AA)
                    for _ in range(12):writer.write(view)
            writer.release()


if __name__=='__main__':main()
