import pytest
import torch
from torch import nn
from vsr_project.vgg_disagreement import normalized_disagreement,disagreement_weight,VGGDisagreement

def test_consensus_including_zero_has_zero_distance():
    x=torch.rand(2,8,5,7)
    assert torch.count_nonzero(normalized_disagreement(x,x))==0
    assert torch.count_nonzero(normalized_disagreement(x*0,x*0))==0

def test_distance_is_symmetric_and_detects_direction_change():
    a=torch.tensor([1.,0.]).reshape(1,2,1,1);b=a.flip(1)
    torch.testing.assert_close(normalized_disagreement(a,b),torch.ones(1,1,1,1))
    torch.testing.assert_close(normalized_disagreement(a,b),normalized_disagreement(b,a))

def test_weight_monotone_fixed_scale():
    d=torch.tensor([0.,.01,.1,.5,1.]);w=disagreement_weight(d)
    assert w[0]==0 and w[2]==.5
    assert torch.all(w[1:]>w[:-1]) and w[-1]<1
    with pytest.raises(ValueError):disagreement_weight(d,0)

def test_frozen_inference_and_blend_direction():
    feature=nn.Conv2d(3,4,1,bias=False)
    router=VGGDisagreement(feature);router.train()
    assert not router.training and not feature.training
    assert all(not p.requires_grad for p in router.parameters())
    a=torch.rand(1,3,8,8,requires_grad=True);b=torch.rand_like(a)
    same,maps=router(a,a)
    torch.testing.assert_close(same,a);assert torch.count_nonzero(maps['tecogan_weight'])==0
    fused,maps=router(a,b);w=maps['tecogan_weight']
    torch.testing.assert_close(fused,a*(1-w)+b*w)
    assert fused.shape==a.shape and not fused.requires_grad
    assert torch.all(fused>=torch.minimum(a,b)) and torch.all(fused<=torch.maximum(a,b))
