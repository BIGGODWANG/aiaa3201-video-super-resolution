import numpy as np
import pytest
from scripts.evaluate_complete_fusion import stress
from scripts.merge_complete_heldout import METHODS, SEQUENCES, validate_coverage, aggregate_rows


def synthetic_rows():
    return [{'mode':mode,'sequence':seq,'method':method,'start_frame':start,'frames':min(7,100-start),
             'psnr':20 if start==98 else 30,'ssim':.8,'lpips':.2,'tlpips_error':.01}
            for mode in ['clean','stress'] for seq in SEQUENCES for method in METHODS for start in range(14,100,7)]


def test_stress_continuation_matches_one_uninterrupted_seed_stream():
    frames=np.random.default_rng(9).random((18,64,96,3),dtype=np.float32)
    rng=np.random.default_rng(20261206)
    original=stress(frames[:14],rng)
    extension=stress(frames[14:],rng)
    continued=np.random.default_rng(20261206)
    for _ in range(14):continued.normal(0,8/255,frames[0].shape)
    np.testing.assert_array_equal(stress(frames[14:],continued),extension)
    np.testing.assert_array_equal(stress(frames,np.random.default_rng(20261206)),np.concatenate([original,extension]))


def test_reserved_coverage_rejects_overlap_missing_data_and_development_frames():
    rows=synthetic_rows();validate_coverage(rows)
    with pytest.raises(ValueError):validate_coverage(rows+[rows[0]])
    with pytest.raises(ValueError):validate_coverage(rows[1:])
    changed=[dict(row) for row in rows];changed[0]['start_frame']=0
    with pytest.raises(ValueError):validate_coverage(changed)


def test_short_final_chunk_is_frame_weighted_and_temporal_pairs_exclude_resets():
    aggregate=aggregate_rows(synthetic_rows())
    assert len(aggregate)==16
    for row in aggregate:
        assert row['frames']==344 and row['temporal_pairs']==292
        assert row['psnr']==pytest.approx((84*30+2*20)/86)
