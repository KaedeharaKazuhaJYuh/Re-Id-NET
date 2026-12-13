import numpy as np, torch
from torch.nn import functional as F
from visibility_head import head,predict,placebo
from blind_match import paired
from deep_ablation import norm

def pack(f,x,nets):
    if len(nets)!=3:raise ValueError("expected three visibility heads")
    token=F.adaptive_avg_pool2d(f.float(),(4,4)).flatten(2).transpose(1,2)
    w=torch.stack([F.adaptive_avg_pool2d(predict(net,x),(4,4)).flatten(1) for net in nets],dim=2)
    return torch.cat([token,w],2)

def compare(dense,global_feat,g,parts,ids,focus=None):
    results={}
    g=norm(g[:,:,:320])
    for phase,(base,packed) in parts.items():
        q=norm(packed[:,:,:320])
        w=packed[:,:,320:]
        sim=np.stack([q[:,i]@g[:,i].T for i in range(16)],axis=1)
        seq=range(len(q))
        mask=dense.vertical_mask(256,128,seq) if phase=='vertical' else dense.base.p.visible_masks(256,128,seq)['clean' if phase=='clean' else 'heavy']
        gt=F.adaptive_avg_pool2d(mask,(4,4))
        shifted=placebo(gt,phase).flatten(1).numpy()
        target=gt.flatten(1).numpy()
        weights=dict(grid=np.ones_like(target),known=target,shift=shifted,ensemble=w.mean(2),seed7=w[:,:,0],seed17=w[:,:,1],seed29=w[:,:,2])
        arms={'global_only':base}
        for k,a in weights.items():
            if not np.isfinite(a).all() or (a.sum(1)<=0).any():raise ValueError('weights')
            arms[k]=.75*base+.25*(sim*a[:,:,None]).sum(1)/a.sum(1,keepdims=True)
        out=paired(arms,ids)
        for k,a in weights.items():out[k]['mae']=float(abs(a-target).mean())
        results[phase]=out
    return results
