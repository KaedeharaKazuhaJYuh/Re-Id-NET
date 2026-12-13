import numpy as np
from deep_ablation import norm

def inputs(base,packed,g):
    q=norm(packed[:,:,:320]);gt=norm(g[:,:,:320])
    w=packed[:,:,320:].mean(2)
    sim=np.stack([q[:,i]@gt[:,i].T for i in range(16)],axis=1)
    def score(a):return .75*base+.25*(sim*a[:,:,None]).sum(1)/a.sum(1,keepdims=True)
    return score(np.ones_like(w)),score(w),w

