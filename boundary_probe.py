"""Training-only boundary ablation. Selection is independent of identity labels."""
import numpy as np
from layer_probe import matrices
from split_probe import split

def boundary(base,alt,lo=40,hi=60,k=50):
    if not 1<=lo<k<hi<=base.shape[1] or base.shape!=alt.shape:raise ValueError('bounds')
    order=np.argsort(-base,axis=1,kind='stable')
    band=order[:,lo:hi].copy()
    rank=np.argsort(np.argsort(-alt,axis=1,kind='stable'),axis=1)
    pos=np.take_along_axis(rank,band,axis=1)
    keep=pos<=np.partition(pos,k-lo-1,axis=1)[:,k-lo-1,None]
    order[:,lo:hi]=np.take_along_axis(band,np.argsort(~keep,axis=1,kind='stable'),axis=1)
    return -np.argsort(order,axis=1)

def metrics(s,ids):
    q,c,g,d=ids
    if len(np.unique(q))!=len(q) or (g<0).any() or not np.isfinite(s).all():raise ValueError('protocol')
    same=q[:,None]==g[None,:]
    if (same&(c[:,None]==d[None,:])).any() or not same.any(1).all():raise ValueError('gallery')
    order=np.argsort(-s,axis=1,kind='stable')
    hit=np.take_along_axis(same,order,axis=1)
    i,j=np.nonzero(hit)
    ap=np.bincount(i,weights=hit.cumsum(1)[i,j]/(j+1))/hit.sum(1)
    return np.column_stack((hit.argmax(1)+1,ap))

def evaluate(v,g,ids):
    s=matrices(v,g)
    a,b=s['stage3'],s['mixed']
    locked,_=split(a,b)
    arms={'stage3':a,'mixed_lock1':locked,'band40_60':boundary(a,b),'pool_only':boundary(a,b,1,a.shape[1])}
    return {name:metrics(x,ids) for name,x in arms.items()}

def summarize(r,reps=10000):
    names=list(next(iter(r.values())))
    data={key:np.stack([v[key] for v in r.values()]) for key in names}
    base=data['stage3']
    n=base.shape[1]
    if base.shape!=(4,n,2):raise ValueError('expected four conditions')
    idx=np.random.default_rng(20261214).integers(n,size=(reps,n),dtype=np.int32)
    out={}
    for name,x in data.items():
        if not np.array_equal(x[:,:,0]==1,base[:,:,0]==1):raise ValueError('head changed')
        if name=='pool_only' and not np.array_equal(x[:,:,0]<=50,data['mixed_lock1'][:,:,0]<=50):raise ValueError('pool')
        if name=='band40_60' and not np.array_equal(np.minimum(x[:,:,0],41),np.minimum(base[:,:,0],41)):raise ValueError('prefix')
        h=x[:,:,0]<=50
        ref=base[:,:,0]<=50
        row={}
        for ph,a,b,z in zip(r,h,ref,x):
            row[ph]=dict(top1=int((z[:,0]==1).sum()),top50=int(a.sum()),mAP=float(z[:,1].mean()),wins=int((a&~b).sum()),losses=int((~a&b).sum()))
        for key,d in [('map',x[:,:,1]-base[:,:,1]),('r50',h.astype(float)-ref)]:
            paired=d.mean(0)*100
            row[key+'_pp']=[float(paired.mean()),*np.quantile(paired[idx].mean(1),[.025,.975]).tolist()]
        out[name]=row
    return out
