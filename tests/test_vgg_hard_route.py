import pytest
import torch
from vsr_project.vgg_disagreement import hard_route

def test_exact_rgb_expert_selection_and_threshold_tie():
    a=torch.arange(18,dtype=torch.float32).reshape(1,3,2,3)/20;b=a+.03
    d=torch.tensor([[[[0.,.1,.10001],[.8,.04,1.]]]])
    result,mask=hard_route(a,b,d)
    assert mask.dtype==torch.bool
    assert torch.equal(result[:,:,0,0],a[:,:,0,0])
    assert torch.equal(result[:,:,0,1],a[:,:,0,1])
    assert torch.equal(result[:,:,0,2],b[:,:,0,2])
    assert torch.equal(result,torch.where((d>.1).expand_as(a),b,a))
    assert not ((result!=a)&(result!=b)).any()

def test_semantics_protection_has_priority():
    a=torch.zeros(1,3,1,3);b=torch.ones_like(a);d=torch.ones(1,1,1,3)
    out,mask=hard_route(a,b,d,eligible=torch.tensor([[[[1,0,1]]]]),protected=torch.tensor([[[[1,0,0]]]]))
    assert torch.equal(mask,torch.tensor([[[[False,False,True]]]]))
    assert torch.equal(out[:,:,:,:2],a[:,:,:,:2])

def test_reject_invalid_distance_or_threshold():
    a=torch.zeros(1,3,2,2)
    with pytest.raises(ValueError):hard_route(a,a,torch.zeros(1,1,2,2),threshold=-1)
    with pytest.raises(ValueError):hard_route(a,a,torch.zeros(1,1,1,1))
    with pytest.raises(ValueError):hard_route(a,a,torch.full((1,1,2,2),float('nan')))
