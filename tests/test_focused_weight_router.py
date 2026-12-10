import numpy as np
import torch
from vsr_project.focused_weight_router import TemporalWeightRouter,temporal_inputs,focused_loss,predict_focused
from vsr_project.focused_weight_router import reference_separation_loss


def test_temporal_features_and_temporal_convolution_gradients():
    x=torch.zeros(3,18,32,40)
    x[:,0:3]=.4;x[:,3:6]=.1;x[:,6:9]=.7;x[:,12:15]=.2;x[:,9:12]=.8;x[:,15:18]=.1
    features=temporal_inputs(x)
    assert features.shape==(3,30,32,40)
    torch.testing.assert_close(features[:,18:21],torch.full((3,3,32,40),.3))
    torch.testing.assert_close(features[:,27:30],torch.full((3,3,32,40),.2))
    model=TemporalWeightRouter();pred=model(torch.rand_like(x))
    assert pred.shape==(1,1,32,40)
    focused_loss(pred[0,0],torch.rand(32,40)).backward()
    assert model.time[0].weight.grad.abs().sum()>0
    assert model.attention.weight.grad.abs().sum()>0


def test_high_reference_errors_receive_more_loss_without_erasing_low_errors():
    target=torch.zeros(32,32);target[:16]=.8
    high_error=target.clone();high_error[:16]=.3
    low_error=target.clone();low_error[16:]=.5
    assert focused_loss(high_error,target)>focused_loss(low_error,target)>0
    assert focused_loss(target,target)==0


def test_clipwise_predictor_processes_ordered_pairs_together():
    class ClipModel(torch.nn.Module):
        clipwise=True
        def forward(self,x):
            assert x.shape[0]==6
            return x[:,:1].mean(0,keepdim=True)
    x=np.full((6,18,8,8),.36,np.float32)
    np.testing.assert_allclose(predict_focused(ClipModel(),x,torch.device('cpu')),.4)


def test_global_darkening_cannot_satisfy_reference_separation():
    target=torch.zeros(32,32);target[:16]=.9
    for value in [.1,.4,.9]:
        torch.testing.assert_close(reference_separation_loss(torch.full_like(target,value),target),torch.tensor(.5))
    assert reference_separation_loss(target,target)==0


def test_separation_does_not_force_nonexistent_high_region():
    assert reference_separation_loss(torch.ones(32,32),torch.zeros(32,32))==0
