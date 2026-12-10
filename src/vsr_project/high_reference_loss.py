"""One-factor ablation: only increase reference-high pixel contribution."""
from torch.nn import functional as F


def high_reference_loss(pred,target,strength=2.):
    pred=pred[4:-4,4:-4];target=target[4:-4,4:-4]
    weight=1+strength*target
    error=F.smooth_l1_loss(pred,target,beta=.05,reduction='none')
    return (error*weight).sum()/weight.sum()
