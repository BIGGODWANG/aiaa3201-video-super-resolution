import numpy as np
import torch
from vsr_project.direct_weight_router import DirectWeightRouter,reference_weights,predict_direct


def test_direct_reference_is_candidate_argmin_per_metric():
    scores=np.ones((2,11,8,12),np.float32)
    scores[0,2,:,:6]=0;scores[0,8,:,6:]=0;scores[1,5]=0
    np.testing.assert_allclose(reference_weights(scores,0)[:,:6],.2)
    np.testing.assert_allclose(reference_weights(scores,0)[:,6:],.8)
    np.testing.assert_allclose(reference_weights(scores,1),.5)


def test_dense_direct_head_backpropagates_and_has_no_phase_shuffle():
    model=DirectWeightRouter();other=DirectWeightRouter()
    assert not any(isinstance(m,torch.nn.PixelShuffle) for m in model.modules())
    assert not {p.data_ptr() for p in model.parameters()} & {p.data_ptr() for p in other.parameters()}
    out=model(torch.rand(2,18,33,41))
    assert out.shape==(2,1,33,41)
    assert out.min()>=0 and out.max()<=1
    torch.nn.functional.smooth_l1_loss(out,torch.full_like(out,.8)).backward()
    assert model.head.weight.grad.abs().sum()>0
    assert other.head.weight.grad is None


def test_pair_average_then_tenth_rounding():
    class FirstChannel(torch.nn.Module):
        def forward(self,x):return x[:,:1]
    inputs=np.zeros((2,18,8,8),np.float32);inputs[0,0]=.26;inputs[1,0]=.36
    result=predict_direct(FirstChannel(),inputs,torch.device('cpu'))
    np.testing.assert_allclose(result,.3)
