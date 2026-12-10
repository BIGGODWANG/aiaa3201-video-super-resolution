import numpy as np
import torch
from vsr_project.independent_routers import SingleMetricRouter,choose,average_weight_maps


def test_two_networks_do_not_share_parameters():
    a,b=SingleMetricRouter(),SingleMetricRouter()
    assert all(p.data_ptr()!=q.data_ptr() for p,q in zip(a.parameters(),b.parameters()))
    assert a(torch.zeros(2,19,32,32)).shape==(2,3)


def test_candidate_selection_anchors_no_fusion_at_zero():
    scores=np.array([[10,-.1,-.2],[-5,.1,.3],[1,0,0]],np.float32)
    assert choose(scores).tolist()==[0,2,0]


def test_mean_weights_equal_mean_reconstructions():
    a=np.array([[0,.5,1]],np.float32);b=np.array([[1,0,.5]],np.float32)
    w=average_weight_maps(a,b)
    assert np.allclose(w,[[.5,.25,.75]])
    stable=np.array([[.2,.3,.6]]);generated=np.array([[.8,.1,.4]])
    assert np.allclose(stable+w*(generated-stable),((stable+a*(generated-stable))+(stable+b*(generated-stable)))/2)
