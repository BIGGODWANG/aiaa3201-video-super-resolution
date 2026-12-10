import numpy as np
from vsr_project.perceptual_router import select_weights,encode_patch


def test_joint_selection_rejects_one_metric_tradeoff():
    p=np.zeros((3,2,5),np.float32)
    p[0,:,2]=[.8,-.1]
    p[1,:,2]=[.2,.1]
    p[1,:,3]=[.4,.05]
    p[2,:,4]=[.1,.3]
    idx,w=select_weights(p)
    assert idx.tolist()==[0,2,4]
    assert np.allclose(w,[0,.5,1])
    assert select_weights(p,fixed_half=True)[0].tolist()==[0,2,0]


def test_previous_weight_is_observable_without_ground_truth():
    image=np.full((64,64,3),.4,np.float32)
    a=encode_patch(*([image]*6),np.zeros((64,64),np.float32))
    b=encode_patch(*([image]*6),np.ones((64,64),np.float32))
    assert a.shape==(19,32,32)
    assert np.array_equal(a[:18],b[:18])
    assert a[18].max()==0 and b[18].min()==255


def test_clip_mode_excludes_untrained_candidates():
    p=np.ones((1,2,5),np.float32)
    p[:,:,1]=100
    p[:,:,3]=200
    p[:,:,4]=2
    idx,w=select_weights(p,valid_indices=[0,2,4])
    assert idx.tolist()==[4] and w.tolist()==[1]
