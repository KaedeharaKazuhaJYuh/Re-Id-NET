"""Development only. Select a raw head without labels, then apply protocol masks."""
import sys,json
from pathlib import Path
from collections import Counter
import numpy as np
import fixed_eval as f

ARMS=('base','fixed','soft','one','reciprocal','global_soft','local_soft',
      'adaptive','adaptive_base','adaptive_reciprocal','always_local_reciprocal')
BINS=('agree','weak','middle','strong')
def choose(g,l,pool):
    # Standardize pairwise evidence on the identical candidate pool.
    i,j=pool[g[pool].argmax()],pool[l[pool].argmax()]
    if i==j:return i,'agree'
    cost=float(g[i]-g[j])/max(float(np.std(g[pool])),1e-8)
    gain=float(l[j]-l[i])/max(float(np.std(l[pool])),1e-8)
    ratio=gain/(cost+gain+1e-12)
    return (j if gain>cost else i),('weak' if ratio<1/3 else 'strong' if ratio>=2/3 else 'middle')

def promote(h,tail):
    return np.r_[h,tail[tail!=h]]

def evaluate(scores,q,t,ids,global_q,global_g):
    pid,cam,g,gcam=ids
    x,y=f.unit(global_q),f.unit(global_g)
    if len(set(pid))!=len(pid) or not np.allclose(x@y.T,scores['equal'],rtol=0,atol=5e-6):
        raise ValueError('alignment')
    a,b,e=[np.argsort(-scores[k],axis=1,kind='stable') for k in ('backbone','fusion','equal')]
    rec=f.rerank(x,y)
    rows={k:[] for k in ARMS}
    events=Counter()
    for i,identity in enumerate(pid):
        s=scores['equal'][i]
        local=(t*q[i]).sum(2).mean(1)
        pool=f.pool_for(a[i],b[i],e[i],200)
        d=dict(f.decisions(e[i],pool,s,local,a[i,0]==b[i,0]))
        h,group=choose(s,local,pool)
        soft=d['soft5']
        j=d['one'][0]
        orders=dict(base=e[i],fixed=d['head9'],soft=soft,one=d['one'],reciprocal=rec[i],
            global_soft=promote(e[i,0],soft),local_soft=promote(j,soft),adaptive=promote(h,soft),
            adaptive_base=promote(h,e[i]),adaptive_reciprocal=promote(h,rec[i]),
            always_local_reciprocal=promote(j,rec[i]))
        valid=(g>=0)&~((g==identity)&(gcam==cam[i]))
        pos=valid&(g==identity)
        if not pos.any():raise ValueError('no positive')
        for k,order in orders.items():rows[k].append(f.metric(order,valid,pos))
        events[group+'/n']+=1
        events[group+'/switch']+=int(h!=e[i,0])
        events[group+'/filtered']+=int(not valid[h])
        for name,ref in [('local_soft','global_soft'),('adaptive','global_soft'),('adaptive','fixed'),
                         ('adaptive','base'),('adaptive_base','base'),('adaptive_reciprocal','reciprocal')]:
            change=rows[name][-1][0]-rows[ref][-1][0]
            key=group+'/'+name+'-'+ref+'/'
            events[key+('win' if change>0 else 'loss' if change<0 else 'tie')]+=1
    return {k:np.array(v)[np.argsort(pid)] for k,v in rows.items()},dict(events)

def aggregate(parts):
    raw={p:v[0] for p,v in parts.items()}
    pooled={k:np.mean([r[k] for r in raw.values()],0) for k in ARMS}
    means={p:{k:v.mean(0).tolist() for k,v in m.items()} for p,m in dict(raw,pooled=pooled).items()}
    idx=np.random.default_rng(1219).integers(len(pooled['base']),size=(5000,len(pooled['base'])))
    paired={}
    for ref in ('base','fixed','global_soft','local_soft','soft'):
        delta=100*(pooled['adaptive']-pooled[ref])[:,:2]
        paired[ref]=np.vstack([delta.mean(0),np.quantile(delta[idx].mean(1),[.025,.975],axis=0)]).T.tolist()
    return dict(means=means,events={p:v[1] for p,v in parts.items()},paired=paired)

