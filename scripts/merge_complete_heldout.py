"""Validate disjoint frozen runs and combine 344 reserved REDS4 targets per condition."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

METHODS={'basicvsr','old_hybrid','basicvsr_pp','realesrgan','uniform_pp_gan',
         'learned_no_semantic','learned_no_temporal','full_system'}
SEQUENCES={'000','011','015','020'}


def read_csv(path):
    with Path(path).open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path,rows):
    path=Path(path);temporary=path.with_suffix('.tmp')
    with temporary.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temporary.replace(path)


def validate_coverage(rows,expected_frames=range(14,100)):
    expected=set(expected_frames)
    keys=set()
    for mode in ['clean','stress']:
        for seq in SEQUENCES:
            for method in METHODS:
                coverage=[]
                for r in rows:
                    if (r['mode'],r['sequence'],r['method'])!=(mode,seq,method):continue
                    key=(mode,seq,method,int(r['start_frame']))
                    if key in keys:raise ValueError(f'Duplicate block {key}')
                    keys.add(key)
                    start=int(r['start_frame']);count=int(float(r['frames']))
                    if start<14 or (start-14)%7 or count!=min(7,100-start):
                        raise ValueError(f'Changed seven-frame context: {key}, {count}')
                    coverage.extend(range(start,start+count))
                    if not all(np.isfinite(float(r[k])) for k in ['psnr','ssim','lpips','tlpips_error']):
                        raise ValueError(f'Invalid metric {key}')
                if len(coverage)!=len(set(coverage)) or set(coverage)!=expected:
                    raise ValueError(f'Incomplete or overlapping frames: {mode}/{seq}/{method}')
    if len(rows)!=len(keys):raise ValueError('Unexpected mode, sequence or method')


def aggregate_rows(rows,per_sequence=False):
    output=[]
    for mode in ['clean','stress']:
        for method in sorted(METHODS):
            for seq in sorted(SEQUENCES) if per_sequence else [None]:
                subset=[r for r in rows if r['mode']==mode and r['method']==method and (seq is None or r['sequence']==seq)]
                weights=np.array([float(r['frames']) for r in subset]);pairs=weights-1
                item={'mode':mode,'method':method,**({'sequence':seq} if seq else {}),'frames':int(weights.sum()),
                      'temporal_pairs':int(pairs.sum())}
                for key in ['psnr','ssim','lpips']:
                    item[key]=float(np.average([float(r[key]) for r in subset],weights=weights))
                item['tlpips_error']=float(np.average([float(r['tlpips_error']) for r in subset],weights=pairs))
                output.append(item)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,default=Path('results/part3_complete/reds4_heldout_v2'))
    p.add_argument('--extension',type=Path,default=Path('results/part3_complete/reds4_extension_v2'))
    p.add_argument('--output',type=Path,default=Path('results/part3_complete/reds4_heldout344_v2'))
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    roots=[args.original,args.extension]
    protocols=[json.loads((r/'protocol.json').read_text()) for r in roots]
    assert all(x['complete'] for x in protocols),'A source run is still incomplete'
    for key in ['sequences','scale','color','crop_hr_pixels','source_lr','gate_sha256','temporal_context']:
        assert protocols[0][key]==protocols[1][key],f'Changed protocol: {key}'
    for key in ['blur_sigma','noise_std','jpeg_quality','seed']:
        assert protocols[0]['stress'][key]==protocols[1]['stress'][key]
    assert protocols[1]['stress']['stream_origin_frame']==protocols[0]['start_frame']==14
    assert protocols[0]['frames_per_sequence']==14 and protocols[1]['start_frame']==28 and protocols[1]['frames_per_sequence']==72
    rows=[r for root in roots for r in read_csv(root/'rows.csv')]
    validate_coverage(rows)
    rows.sort(key=lambda r:(r['mode'],r['sequence'],int(r['start_frame']),r['method']))
    write_csv(args.output/'rows.csv',rows)
    aggregate=aggregate_rows(rows);per_sequence=aggregate_rows(rows,True)
    write_csv(args.output/'aggregate.csv',aggregate);write_csv(args.output/'per_sequence.csv',per_sequence)
    diagnostics=[r for root in roots for r in read_csv(root/'diagnostics.csv')]
    fields=list(read_csv(args.original/'diagnostics.csv')[0])
    shared=[{k:r[k] for k in fields} for r in diagnostics]
    assert len(shared)==104 and len({(r['mode'],r['sequence'],r['start']) for r in shared})==104
    assert max(float(r['max_protected_change']) for r in shared)==0
    write_csv(args.output/'diagnostics.csv',shared)
    diagnostic_summary=[]
    for mode in ['clean','stress']:
        selected=[r for r in shared if r['mode']==mode]
        weights=[float(r['samples']) for r in selected]
        item={'mode':mode,'blocks':len(selected),'frames':344,'samples':int(sum(weights)),'max_protected_change':0}
        for key in ['brier','ece','positive_fraction','mean_weight','texture_fraction','protected_fraction']:
            item['mean_block_ece' if key=='ece' else key]=float(np.average([float(r[key]) for r in selected],weights=weights))
        # A deployed, GT-free baseline predicts probability zero for generative benefit.
        # Binary labels make its Brier score exactly the observed positive frequency.
        item['zero_benefit_probability_brier']=item['positive_fraction']
        item['zero_benefit_probability_mean_block_ece']=item['positive_fraction']
        diagnostic_summary.append(item)
    write_csv(args.output/'diagnostic_summary.csv',diagnostic_summary)
    bins=[]
    extension_diagnostics=read_csv(args.extension/'diagnostics.csv')
    for mode in ['clean','stress']:
        selected=[r for r in extension_diagnostics if r['mode']==mode]
        for b in range(10):
            count=sum(int(float(r[f'bin{b}_count'])) for r in selected)
            bins.append({'mode':mode,'low':b/10,'high':(b+1)/10,'count':count,
                         'probability':sum(float(r[f'bin{b}_prob_sum']) for r in selected)/count if count else 0,
                         'observed_benefit':sum(float(r[f'bin{b}_label_sum']) for r in selected)/count if count else 0,
                         'coverage':'new 288 frames only; prior 56 frames have no stored bin sufficient statistics'})
    write_csv(args.output/'calibration_bins_extension.csv',bins)
    lookup={(r['mode'],r['method']):r for r in aggregate};rng=np.random.default_rng(891);changes=[]
    for mode in ['clean','stress']:
        for baseline in ['old_hybrid','basicvsr_pp']:
            full=lookup[mode,'full_system'];ref=lookup[mode,baseline]
            selected={(r['sequence'],int(r['start_frame'])):r for r in rows if r['mode']==mode and r['method']=='full_system'}
            base={(r['sequence'],int(r['start_frame'])):r for r in rows if r['mode']==mode and r['method']==baseline}
            delta=np.array([float(selected[k]['lpips'])-float(base[k]['lpips']) for k in selected])
            weights=np.array([float(selected[k]['frames']) for k in selected])
            indices=rng.integers(0,len(delta),(5000,len(delta)))
            block_ci=np.quantile(np.sum(delta[indices]*weights[indices],1)/np.sum(weights[indices],1),[.025,.975])
            scene_delta=np.array([np.average([float(selected[k]['lpips'])-float(base[k]['lpips']) for k in selected if k[0]==seq],
                                            weights=[float(selected[k]['frames']) for k in selected if k[0]==seq]) for seq in sorted(SEQUENCES)])
            scene_ci=np.quantile(scene_delta[rng.integers(0,4,(5000,4))].mean(1),[.025,.975])
            changes.append({'mode':mode,'baseline':baseline,'psnr_delta_db':full['psnr']-ref['psnr'],
                            'lpips_reduction_percent':100*(1-full['lpips']/ref['lpips']),
                            'tlpips_error_reduction_percent':100*(1-full['tlpips_error']/ref['tlpips_error']),
                            'lpips_delta_block_bootstrap_95ci':block_ci.tolist(),
                            'lpips_delta_sequence_cluster_95ci':scene_ci.tolist(),
                            'warning':'52 blocks per condition are correlated within only four scenes; sequence-cluster intervals remain imprecise.'})
    (args.output/'comparisons.json').write_text(json.dumps(changes,indent=2))
    protocol={**protocols[1],'start_frame':14,'frames_per_sequence':86,'frames_per_condition':344,'temporal_pairs_per_condition':292,
              'sources':[{'root':str(root),'rows_sha256':hashlib.sha256((root/'rows.csv').read_bytes()).hexdigest()} for root in roots],
              'training':'Frozen v2: Night Flight + Vid4 development; no additional training or test-based calibration',
              'calibration_plot_scope':'new 288 frames only; combined scalar diagnostics use all 344',
              'complete':True}
    calibration_path=Path('results/part3_complete/training_v2/calibration.json')
    calibration=json.loads(calibration_path.read_text())
    assert calibration['checkpoint_sha256']==protocol['gate_sha256']
    assert hashlib.sha256(Path('checkpoints/calibrated_risk_gate_v2.pt').read_bytes()).hexdigest()==protocol['gate_sha256']
    protocol['development_calibration_positive_fraction']=calibration['after']['positive_fraction']
    asset_checks=args.extension/'asset_checks.json'
    if asset_checks.exists():
        protocol['asset_checks']=json.loads(asset_checks.read_text())
        assert len(protocol['asset_checks'])==8 and all(x['matches_pinned_asset'] for x in protocol['asset_checks'])
    protocol['training_metadata_note']='Prior 56-frame protocol retained a stale Night Flight-only template string. The v2 trainer and hash-bound calibration log verify mixed Vid4 and Night Flight development data.'
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    Path('benchmarks').mkdir(exist_ok=True)
    write_csv(Path('benchmarks/part3_heldout344.csv'),aggregate)
    write_csv(Path('benchmarks/part3_heldout344_diagnostics.csv'),diagnostic_summary)
    print(json.dumps({'frames_per_condition':344,'rows':len(rows),'blocks_per_condition':52,'comparisons':changes,'diagnostics':diagnostic_summary},indent=2))


if __name__=='__main__':main()
