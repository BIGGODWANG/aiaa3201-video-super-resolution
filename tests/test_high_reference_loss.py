import torch
from torch.nn import functional as F
from vsr_project.high_reference_loss import high_reference_loss


def test_zero_strength_reproduces_original_loss_and_gradients():
    torch.manual_seed(7);a=torch.rand(32,32,requires_grad=True);b=a.detach().clone().requires_grad_(True);y=torch.rand(32,32)
    old=F.smooth_l1_loss(a[4:-4,4:-4],y[4:-4,4:-4],beta=.05)
    new=high_reference_loss(b,y,strength=0)
    torch.testing.assert_close(old,new);old.backward();new.backward();torch.testing.assert_close(a.grad,b.grad)


def test_only_reference_high_locations_get_more_relative_penalty():
    y=torch.zeros(32,32);y[:16]=.8;copy=y.clone()
    high=y.clone();high[:16]=.3;low=y.clone();low[16:]=.5
    assert high_reference_loss(high,y)>high_reference_loss(low,y)>0
    torch.testing.assert_close(y,copy)
    assert high_reference_loss(y,y)==0


def test_uniform_reference_reduces_to_original_normalized_loss():
    a=torch.rand(32,32);y=torch.full_like(a,.8)
    torch.testing.assert_close(high_reference_loss(a,y),F.smooth_l1_loss(a[4:-4,4:-4],y[4:-4,4:-4],beta=.05))
