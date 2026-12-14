"""Stable label-free candidate selection. All labels enter only at evaluation."""
import numpy as np
from layer_probe import matrices,compare

def split(base,alt,k=50):
    if base.shape!=alt.shape or not 1<=k<=base.shape[1] or not np.isfinite(base).all() or not np.isfinite(alt).all():
        raise ValueError("score shape, cutoff or values")
    order=np.argsort(-base,axis=1,kind="stable")
    # Rank 1 stays first. All other entries follow the alternative.
    locked=alt.astype(float,copy=True)
    locked[np.arange(len(order)),order[:,0]]=np.inf
    locked=-np.argsort(np.argsort(-locked,axis=1,kind="stable"),axis=1)
    # Original index breaks score ties. Leave ranks k+1 onward intact.
    ix=np.sort(order[:,:k],axis=1)
    local=np.argsort(-np.take_along_axis(alt,ix,axis=1),axis=1,kind="stable")
    order[:,:k]=np.take_along_axis(ix,local,axis=1)
    return locked,-np.argsort(order,axis=1)

def evaluate(v,g,ids):
    scores=matrices(v,g)
    for key in ('stage2','mixed'):
        scores[key+'_lock1'],scores[key+'_rerank50']=split(scores['stage3'],scores[key])
    return compare(scores,ids)
