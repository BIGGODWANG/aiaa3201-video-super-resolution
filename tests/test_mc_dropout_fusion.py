import numpy as np
import pytest,torch
from torch import nn
from vsr_project.mc_dropout_fusion import inference_dropout,variance_weight,semantic_blend,mc_prediction_variance
class Toy(nn.Module):
    def __init__(self):
        super().__init__();self.generator=nn.Module();self.generator.resblocks=nn.ModuleList([nn.Identity() for _ in range(8)])
    def step(self,x,prev_lr,prev_sr):
        y=x.repeat(1,4,1,1)
        y=self.generator.resblocks[7](y).reshape(1,4,3,*x.shape[-2:]).mean(1)
        return y.repeat_interleave(4,2).repeat_interleave(4,3)
def test_dropout_hook_is_scoped_and_restored_on_error():
    model=Toy().eval();x=torch.ones(1,3,8,8)
    before=model.step(x,None,None)
    with pytest.raises(RuntimeError):
        with inference_dropout(model,.5):
            assert not model.training
            raise RuntimeError('test cleanup')
    torch.testing.assert_close(before,model.step(x,None,None))
    assert not model.generator.resblocks[7]._forward_hooks

def test_mc_zero_dropout_seed_and_rng_restoration():
    model=Toy().eval();frames=np.ones((2,8,8,3),np.float32)*.3;device=torch.device('cpu')
    before=torch.random.get_rng_state().clone()
    _,v,_=mc_prediction_variance(model,frames,device,samples=3,p=0)
    assert not v.any();assert torch.equal(before,torch.random.get_rng_state())
    _,a,_=mc_prediction_variance(model,frames,device,samples=4,p=.5,seed=123)
    _,b,_=mc_prediction_variance(model,frames,device,samples=4,p=.5,seed=123)
    np.testing.assert_array_equal(a,b);assert a.max()>0

def test_variance_direction_and_semantic_protection():
    variance=np.array([[0,.001,.1]],np.float32);weight=variance_weight(variance)
    assert weight[0,0]==1 and weight[0,1]==.5 and weight[0,2]<.01
    stable=np.ones((1,3,3),np.float32)*.2;gan=np.ones_like(stable)*.8
    eligible=np.array([[1,0,1]],np.float32);protected=np.array([[1,0,0]],np.float32)
    fused,alpha=semantic_blend(stable,gan,weight,eligible,protected)
    np.testing.assert_array_equal(fused[0,:2],stable[0,:2]);assert alpha[0,0]==alpha[0,1]==0
    assert .2<fused[0,2,0]<.8
