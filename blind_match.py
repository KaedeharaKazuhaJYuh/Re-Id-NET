"""Fixed bottom-quartile trimming, no mask input to scoring."""
import numpy as np
def aggregate(sim):
    if sim.ndim!=3 or sim.shape[1]<4 or not np.isfinite(sim).all():raise ValueError("bad similarities")
    k=sim.shape[1]//4
    return sim.mean(1),np.partition(sim,k,axis=1)[:,k:].mean(1)

def metrics(scores,ids):
    qi,qc,gi,gc=ids
    a=[]
    for j,order in enumerate(np.argsort(-scores,axis=1,kind="stable")):
        same=gi==qi[j]
        valid=(gi>=0)&~(same&(gc==qc[j]))
        rank=np.flatnonzero(same[order[valid[order]]])+1
        if not len(rank):raise ValueError('missing positive')
        a.append([float(rank[0]==1),float(np.mean(np.arange(1,len(rank)+1)/rank)),float(np.any((same&valid)[order[:50]]))])
    return np.asarray(a)

def paired(arms,ids):
    if len(set(ids[0]))!=len(ids[0]):raise ValueError("duplicate query identity")
    ref=metrics(arms['grid'],ids)
    boot=np.random.default_rng(20261213).integers(len(ref),size=(10000,len(ref)))
    results={}
    for key,m in arms.items():
        a=metrics(m,ids)
        d=a-ref
        results[key]=dict(mean=a.mean(0).tolist(),diff=d.mean(0).tolist(),
            ci=np.quantile(d[boot].mean(1),[.025,.975],axis=0).tolist(),
            wins=int((d[:,0]>0).sum()),losses=int((d[:,0]<0).sum()))
    return results


from deep_ablation import norm

def blind_scores(base,q,g):
    q,g=norm(q),norm(g)
    sim=np.stack([q[:,i]@g[:,i].T for i in range(q.shape[1])],axis=1)
    grid,trim=aggregate(sim)
    return .75*base+.25*grid,.75*base+.25*trim

