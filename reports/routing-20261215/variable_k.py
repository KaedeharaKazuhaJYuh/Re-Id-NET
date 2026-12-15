"""Exploratory raw PRCC A/B union pools. Rank labels never enter the NN policy."""
from collections import Counter
from pathlib import Path
import numpy as np
import json,math
KS=(1,3,5,10,15,20,25,30,35,40,45,50,60,75,100,125,150,200)
PH=('clean','rect','vertical')

def miss(n,p,m):
    return math.comb(n-p,m)/math.comb(n,m) if n-p>=m else 0.

def nearest(x):
    x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-10)
    if not np.isfinite(x).all():raise ValueError('features')
    edges=[]
    for i in range(0,len(x),256):
        s=x[i:i+256]@x.T
        s[np.arange(len(s)),i+np.arange(len(s))]=-np.inf
        edges.extend(set(v) for v in np.argsort(-s,axis=1,kind='stable')[:,:10])
    return dict(fixed=edges,mutual=[{j for j in v if i in edges[j]} for i,v in enumerate(edges)])

def select(order,n,h,edges):
    chosen=list(order[:h]);blocked=set();skipped=[]
    for j in chosen:blocked.update(edges[j])
    for j in order[h:]:
        if len(chosen)==n:break
        if j in blocked:skipped.append(j)
        else:chosen.append(j);blocked.update(edges[j])
    chosen.extend(skipped[:n-len(chosen)])
    return np.array(chosen,dtype=int)

def ap(pos):
    r=np.flatnonzero(pos)+1
    return float((np.arange(1,len(r)+1)/r).mean())

def audit(d,edges,ks=KS):
    g,q=np.asarray(d['gallery_ids']),np.asarray(d['query_ids'])
    if len(set(q))!=len(q) or set(g)!=set(q) or min(g)<0:raise ValueError('labels')
    clean=g[d['clean']['equal'].argmax(1)]==q
    results={}
    for phase in PH:
        s=d[phase]
        if any(v.shape!=(len(q),len(g)) or not np.isfinite(v).all() for v in s.values()):raise ValueError('scores')
        a,b,e=[np.argsort(-s[k],axis=1,kind='stable') for k in ('backbone','fusion','equal')]
        err=clean&(g[e[:,0]]!=q)
        # A positive first enters when either branch nominates it.
        first=np.minimum((g[a]==q[:,None]).argmax(1),(g[b]==q[:,None]).argmax(1))+1
        hist=Counter(map(int,first[err]))
        out=[]
        for k in ks:
            metrics={key:Counter(hits=0,gains=0,losses=0,replaced=0,ap_sum=0.,rescued_D100=0,removed_positive=0,random_hits=0.) for key in edges}
            total=Counter(pool_hits=0,slots=0,oracle_hits=0,window_hits=0,ap_sum=0.,D=0)
            for i,pid in enumerate(q):
                pos=g==pid
                pool=np.unique(np.r_[a[i,:k],b[i,:k],e[i,0]])
                n=len(pool);h=max(1,n//5)
                # Base order: incumbent, union by equal score, then remaining equal ranking.
                flag=np.zeros(len(g),bool);flag[pool]=True
                order=np.r_[e[i,flag[e[i]]],e[i,~flag[e[i]]]]
                window=order[:4*n]
                y=pos[order];base=int(y[:n].any())
                total.update(dict(pool_hits=base,slots=n,D=int(err[i] and not base),ap_sum=ap(y),window_hits=int(y[:len(window)].any())))
                # Label-only reference: retain protected prefix, admit first unseen IDs, backfill.
                seen=set(g[order[:h]]);limit=len(seen)+n-h
                for j in window[h:]:
                    if len(seen)>=limit:break
                    seen.add(g[j])
                    if g[j]==pid:break
                total['oracle_hits']+=int(pid in seen)
                for name,graph in edges.items():
                    keep=select(window,n,h,graph)
                    mask=np.zeros(len(g),bool);mask[keep]=True
                    if len(keep)!=n or mask.sum()!=n or keep[0]!=e[i,0]:raise ValueError('budget')
                    m=int((~flag[keep]).sum())
                    hit=int(pos[keep].any())
                    # Uniform removal and addition without replacement, matched to changed slots.
                    pm=0 if y[:h].any() else miss(n-h,int(y[h:n].sum()),n-h-m)*miss(len(window)-n,int(y[n:len(window)].sum()),m)
                    final=np.r_[keep,order[~mask[order]]]
                    metrics[name].update(dict(hits=hit,gains=hit*(1-base),losses=base*(1-hit),replaced=m,
                        ap_sum=ap(pos[final]),rescued_D100=int(err[i] and first[i]>100 and hit and not base),
                        removed_positive=int((pos[pool]&~mask[pool]).sum()),random_hits=1-pm))
            if total['D']!=sum(v for r,v in hist.items() if r>k):raise ValueError('rank parity')
            out.append(dict(k=k,**total,arms=metrics))
        results[phase]=dict(E=int(err.sum()),entry_hist=dict(hist),rows=out)
    return results

if __name__=='__main__':
    import torch,run_frozen_prcc_ab_packed as runner
    old=runner.base.ReID
    feats=[]
    def capture(*args,**kwargs):
        model=old(*args,**kwargs)
        def hook(m,inp,out):feats.append(out['retrieval']['combined'].detach().cpu())
        model.register_forward_hook(hook)
        return model
    original=runner.metric.evaluate_prcc_ab
    def diagnostic(data):
        report=original(data)
        ref=json.loads(Path('/control/reference.json').read_text(encoding='utf-8-sig'))['report']['results']
        if json.loads(json.dumps(report,allow_nan=False))!=ref:raise ValueError('baseline drift')
        f=torch.cat(feats);offset=0;result={}
        for key,d in data.items():
            n=len(d['query_ids']);m=len(d['gallery_ids'])
            gf=f[offset:offset+m];offset+=m
            for phase in (*PH,'clean_repeat'):
                if phase in PH:
                    sim=runner.base.p.score(f[offset:offset+n],gf)
                    if np.max(abs(sim-d[phase]['equal']))>2e-6:raise ValueError('hook drift')
                offset+=n
            result[key]=audit(d,nearest(gf.numpy()))
        if offset!=len(f):raise ValueError('hook length')
        return dict(baseline_exact=True,adaptive=result)
    runner.base.ReID=capture
    runner.metric.evaluate_prcc_ab=diagnostic
    runner.main()
