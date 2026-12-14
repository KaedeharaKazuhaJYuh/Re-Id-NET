"""Fixed transfer check on the calibration partition. No labels in ranking."""
import numpy as np
from layer_probe import matrices
from deep_ablation import norm
from boundary_probe import boundary

def sparse(v,g,a):
    order=np.argsort(-a,axis=1,kind='stable')
    ix=order[:,40:60]
    q=norm(v['tokens']['stage2'])
    t=norm(g['stage2'])
    local=np.stack([np.einsum('nd,nkd->nk',q[:,i],t[ix,i]) for i in range(16)],axis=1).sum(1)/16
    second=.75*np.take_along_axis(v['scores']['equal'],ix,1)+.25*local
    mix=(second+np.take_along_axis(a,ix,1))*.5
    keep=np.zeros_like(ix,dtype=bool)
    np.put_along_axis(keep,np.lexsort((ix,-mix),axis=1)[:,:10],True,axis=1)
    order[:,40:60]=np.take_along_axis(ix,np.argsort(~keep,axis=1,kind='stable'),1)
    return -np.argsort(order,axis=1)

def metrics(s,ids):
    q,c,g,d=ids
    if len(np.unique(q))!=len(q) or not np.isfinite(s).all():raise ValueError('inputs')
    rows=[]
    for pid,cam,o in zip(q,c,np.argsort(-s,axis=1,kind='stable')):
        same=g[o]==pid
        valid=(g[o]>=0)&~(same&(d[o]==cam))
        rank=np.flatnonzero(same[valid])+1
        if not len(rank):raise ValueError('missing positive')
        rows.append([rank[0]==1,np.mean(np.arange(1,len(rank)+1)/rank),np.any((same&valid)[:50]),rank[0]<=50])
    return np.asarray(rows)

def evaluate(v,g,ids):
    s=matrices(v,g)
    a,b=s['stage3'],s['mixed']
    band=boundary(a,b)
    fast=sparse(v,g,a)
    z={'stage3':a,'band':band,'sparse':fast,'pool':boundary(a,b,1,a.shape[1])}
    return {k:metrics(x,ids) for k,x in z.items()},int((fast!=band).any(1).sum())

def summarize(parts,reps=10000):
    ref=np.stack([p['stage3'] for p in parts.values()])
    n=ref.shape[1]
    idx=np.random.default_rng(20261214).integers(n,size=(reps,n),dtype=np.int32)
    results={}
    for arm in ('stage3','band','sparse','pool'):
        x=np.stack([p[arm] for p in parts.values()])
        rows={}
        for ph,a,b in zip(parts,x,ref):
            delta=a-b
            rows[ph]=dict(mean=a.mean(0).tolist(),wins=(delta[:,2]>0).sum().item(),losses=(delta[:,2]<0).sum().item())
        ci={}
        for j,key in enumerate(('rank1','mAP','raw50','valid50')):
            diff=(x-ref)[:,:,j].mean(0)*100
            ci[key]=[float(diff.mean()),*np.quantile(diff[idx].mean(1),[.025,.975]).tolist()]
        results[arm]=dict(phases=rows,delta_pp=ci)
    return results
