"""First valid positive and paired layer results on the training partition only."""
import numpy as np
from deep_ablation import norm

def stats(scores,ids):
    q,c,g,d=map(np.asarray,ids)
    if scores.shape!=(len(q),len(g)) or not np.isfinite(scores).all():
        raise ValueError("scores")
    ranks,ap=[],[]
    for pid,cam,order in zip(q,c,np.argsort(-scores,axis=1,kind="stable")):
        same=g[order]==pid
        valid=(g[order]>=0)&~(same&(d[order]==cam))
        pos=np.flatnonzero(same[valid])+1
        if not len(pos): raise ValueError("missing positive")
        ranks.append(pos[0])
        ap.append(np.mean(np.arange(1,len(pos)+1)/pos))
    return np.array(ranks),float(np.mean(ap))

def compare(scores,ids):
    ref,_=stats(scores["stage3"],ids)
    out={}
    for key,s in scores.items():
        r,ap=stats(s,ids)
        wins=(r==1)&(ref>1)
        out[key]=dict(bins=np.bincount(np.searchsorted([1,5,20,50],r),minlength=5).tolist(),
                      mAP=ap,wins=int(wins.sum()),losses=int(((r>1)&(ref==1)).sum()),
                      wins_beyond50=int((wins&(ref>50)).sum()),
                      recovered50=int(((ref>50)&(r<=50)).sum()),
                      lost50=int(((ref<=50)&(r>50)).sum()))
    return out

def matrices(v,g):
    base=v["scores"]["equal"]
    scores={"global":base}
    for layer in ("stage2","stage3"):
        q,t=norm(v["tokens"][layer]),norm(g[layer])
        if q.shape[1]!=16 or t.shape[1]!=16: raise ValueError("grid")
        local=np.stack([q[:,i]@t[:,i].T for i in range(16)],axis=1).sum(1)/16
        scores[layer]=.75*base+.25*local
    scores["mixed"]=(scores["stage2"]+scores["stage3"])*.5
    return scores

def evaluate(v,g,ids):
    return compare(matrices(v,g),ids)
