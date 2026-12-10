import numpy as np
import torch
from vsr_project.uncertainty_fusion import RiskGate, CalibratedFusion, training_targets, feature_map


def test_training_oracle_chooses_correct_expert():
    gt=np.full((32,32,3),.4,np.float32)
    stable=gt+.1;generative=gt.copy()
    targets=training_targets(stable,generative,gt)
    assert (targets[...,2]==1).all()
    assert targets[...,3].mean()>.99
    swapped=training_targets(generative,stable,gt)
    assert (swapped[...,2]==0).all()
    assert (swapped[...,3]==0).all()


def test_protection_remains_exact_after_motion_smoothing(tmp_path):
    model=RiskGate()
    for parameter in model.parameters():parameter.data.zero_()
    model.net[-1].bias.data[2:]=20
    checkpoint=tmp_path/'gate.pt';torch.save(model.state_dict(),checkpoint)
    protected=np.zeros((32,32),np.float32);protected[8:24,8:24]=1
    def semantic(_):
        return {'eligible':np.ones((32,32),np.float32),'protected':protected}
    fuser=CalibratedFusion(checkpoint,torch.device('cpu'),semantic)
    lr=np.full((8,8,3),.4,np.float32)
    stable=np.full((32,32,3),.4,np.float32);perceptual=stable+.2
    output,maps=fuser.frame(lr,stable,perceptual,lr,np.ones((32,32),np.float32))
    np.testing.assert_array_equal(output[protected>0],stable[protected>0])
    assert output[0,0].mean()>.4
    assert ((maps['weight']>=0)&(maps['weight']<=1)).all()


def test_no_semantic_texture_means_no_transfer(tmp_path):
    model=RiskGate();checkpoint=tmp_path/'gate.pt';torch.save(model.state_dict(),checkpoint)
    semantic=lambda _: {'eligible':np.zeros((32,32),np.float32),'protected':np.zeros((32,32),np.float32)}
    fuser=CalibratedFusion(checkpoint,torch.device('cpu'),semantic)
    stable=np.zeros((32,32,3),np.float32);lr=np.zeros((8,8,3),np.float32)
    result,maps=fuser.frame(lr,stable,np.ones_like(stable))
    np.testing.assert_array_equal(result,stable)
    assert maps['weight'].max()==0


def test_flow_features_follow_static_sequence():
    rng=np.random.default_rng(7);lr=rng.random((16,16,3),dtype=np.float32)
    sr=np.repeat(np.repeat(lr,4,0),4,1)
    features,flow=feature_map(lr,sr,sr,lr.copy())
    assert features.shape==(64,64,10)
    assert np.isfinite(features).all() and np.isfinite(flow).all()
    assert features[...,8].max()<.001
