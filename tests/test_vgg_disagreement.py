import pytest
import torch
from torch import nn
from vsr_project.vgg_disagreement import normalized_disagreement,VGGDisagreement

def test_consensus_including_zero_has_zero_distance():
    x=torch.rand(2,8,5,7)
    assert torch.count_nonzero(normalized_disagreement(x,x))==0
    assert torch.count_nonzero(normalized_disagreement(x*0,x*0))==0

def test_distance_is_symmetric_and_detects_direction_change():
    a=torch.tensor([1.,0.]).reshape(1,2,1,1);b=a.flip(1)
    torch.testing.assert_close(normalized_disagreement(a,b),torch.ones(1,1,1,1))
    torch.testing.assert_close(normalized_disagreement(a,b),normalized_disagreement(b,a))

def test_frozen_distance_has_no_gradients():
    feature=nn.Conv2d(3,4,1,bias=False)
    router=VGGDisagreement(feature);router.train()
    assert not router.training and not feature.training
    assert all(not p.requires_grad for p in router.parameters())
    a=torch.rand(1,3,8,8,requires_grad=True)
    d=router.distance(a,a)
    assert torch.count_nonzero(d)==0 and not d.requires_grad
