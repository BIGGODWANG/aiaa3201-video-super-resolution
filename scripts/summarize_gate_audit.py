"""Summarize selected-pixel accuracy, error budgets and temporal diagnostics."""
import csv
import json
import os
from pathlib import Path

import numpy as np
os.environ.setdefault('MPLCONFIGDIR',str(Path('tmp/matplotlib_gate_audit').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    with path.open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def main():
    root=Path('results/part3_complete/gate_audit_heldout56')
    verification=json.loads((root/'verification.json').read_text())
    assert verification['complete'] and verification['frames']==112
    selected=read(root/'selection_summary.csv')
    summary=[]
    for row in selected:
        if row['sequence']=='all':
            summary.append({k:(float(v) if v and k not in ['mode','sequence','scope'] else v)
                            for k,v in row.items()})
    metrics=read(root/'aggregate.csv')
    historical=read(Path('results/part3_complete/reds4_heldout344_v2/aggregate.csv'))
    effects=[]
    for scope, rows in [('new_56_frame_audit',metrics),('existing_344_frame_evaluation',historical)]:
        for mode in ['clean','stress']:
            base=next(r for r in rows if r['mode']==mode and r['method']=='basicvsr_pp')
            full=next(r for r in rows if r['mode']==mode and r['method']=='full_system')
            effects.append({'scope':scope,'mode':mode,'frames_per_condition':int(float(base['frames'])),
                            'psnr_delta':float(full['psnr'])-float(base['psnr']),
                            **{k+'_reduction_percent':100*(1-float(full[k])/float(base[k]))
                               for k in ['lpips','tlpips_error']}})
    result={'selection_audit':summary,'overall_effects':effects,
            'interpretation_limits':['GT used for scoring only; no new gate training or threshold tuning',
                                     'Pixel correctness means RGB squared error, not human preference',
                                     '56-frame selection audit is a subset of the existing 344-frame held-out evaluation',
                                     'Temporal comparisons use only 48 within-block adjacent pairs per condition; no cross-block continuity claim',
                                     'Small whole-frame temporal changes do not prove flicker-free fusion in selected regions',
                                     'w>0 can include negligible changes; weight thresholds and 8-bit-change scopes are fixed sensitivity checks']}
    (root/'analysis.json').write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(9.2,4.2))
    active=[next(r for r in summary if r['mode']==mode and r['scope']=='weight_positive')
            for mode in ['clean','stress']]
    left=np.zeros(2)
    for key,label,color in [('improved','Improved','#469968'),('worsened','Worsened','#c85d59'),
                            ('neutral','Negligible change','#d5b44c')]:
        values=np.array([r[key+'_percent_selected'] for r in active])
        axes[0].barh(['Clean','Stress'],values,left=left,label=label,color=color)
        for i,v in enumerate(values):
            axes[0].text(left[i]+v/2,i,f'{v:.1f}%',ha='center',va='center',fontsize=9)
        left+=values
    axes[0].set_xlim(0,100)
    axes[0].set_xlabel('Percent of pixels with positive fusion weight')
    axes[0].set_title('Did the selected pixels improve RGB error?')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.31,.075),ncol=3,fontsize=8)
    ratios=[r['gain_loss_ratio'] for r in active]
    axes[1].bar(['Clean','Stress'],ratios,color=['#c85d59','#469968'],width=.5)
    axes[1].axhline(1,color='black',linestyle='--',linewidth=1)
    for i,v in enumerate(ratios):axes[1].text(i,v+.04,f'{v:.2f}',ha='center')
    axes[1].set_ylim(0,2.4)
    axes[1].set_ylabel('Total squared-error reduction / increase')
    axes[1].set_title('Do gains outweigh losses? (>1 is better)')
    fig.suptitle('Frozen gate audit: 56 held-out REDS4 frames per condition')
    fig.text(.02,.015,'GT is used only for scoring. Pixel counts are correlated; RGB error is not perceptual quality.',fontsize=8)
    fig.tight_layout(rect=(0,.18,1,.94))
    fig.savefig(root/'selection_and_error_budget.png',dpi=180)
    plt.close(fig)
    for row in summary:
        if row['scope'] in ['weight_positive','changed_8bit','weight_at_least_1_255']:
            print(row['mode'],row['scope'], 'coverage',round(row['coverage_percent'],4),
                  'good/bad/neutral',*[round(row[k+'_percent_selected'],3) if row[k+'_percent_selected']!='' else None for k in ['improved','worsened','neutral']],
                  'gain/loss',round(row['gain_loss_ratio'],4))
    print(json.dumps(effects,indent=2))


if __name__=='__main__':main()
