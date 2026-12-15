"""Frozen Market calibration. Raw pools are selected before exclusions."""
import numpy as np
import json
from promotion import norm,choose,promote,nearest
from variable_k import ap
PH=('clean','rect','vertical','texture')
DEPTH=(5,20,50,'adaptive')
def select_orders(scores,q,t,edges):
    a,b,e=[np.argsort(-scores[k],kind='stable') for k in ('backbone','fusion','equal')]
    local=(t*q[None,:,:]).sum(2).mean(1)
    mixed=.75*scores['equal']+.25*local
    yield 'base',e,e
    yield 'local_full',np.argsort(-local,kind='stable'),e
    yield 'local_promote',promote(e,local.argmax()),e
    yield 'quarter_full',np.argsort(-mixed,kind='stable'),e
    for k in DEPTH:
        depth=(5 if a[0]==b[0] else 20) if k=='adaptive' else k
        pools=choose(a,b,e,depth,edges)
        pools['equal']=e[:len(pools['union'])]
        for arm,ix in pools.items():
            ix=np.sort(ix)
            for mode,s in [('quarter',mixed),('pure',local)]:
                w=ix[np.argmax(s[ix])]
                yield f'{k}/{arm}/{mode}',promote(e,w),ix

def evaluate(v,gt,edges,ids):
    q,c,g,d=ids
    if len(set(q))!=len(q):raise ValueError('queries')
    t=norm(v['tokens']['stage3'])
    result={}
    for i,pid in enumerate(q):
        orders=list(select_orders({k:x[i] for k,x in v['scores'].items()},t[i],gt,edges))
        valid=(g>=0)&~((g==pid)&(d==c[i]))
        pos=(g==pid)&valid
        if not pos.any():raise ValueError('positive')
        for key,order,pool in orders:
            y=pos[order[valid[order]]]
            result.setdefault(key,[]).append((float(y[0]),ap(y),float(pos[pool].any()),len(pool),float(not valid[order[0]]),float(pos[order[:50]].any())))
    return {k:np.array(v) for k,v in result.items()}

def summarize(values,reps=10000):
    n=len(values['rect']['base'])
    idx=np.random.default_rng(20261216).integers(n,size=(reps,n))
    out={}
    for ph in (*PH,'pooled'):
        data=values[ph] if ph!='pooled' else {k:np.mean([values[p][k] for p in PH],axis=0) for k in values['clean']}
        out[ph]={}
        for k,x in data.items():
            row=dict(mean=x.mean(0).tolist())
            if ph!='pooled':
                diff=x[:,0]-data['base'][:,0]
                row.update(wins=int((diff>0).sum()),losses=int((diff<0).sum()))
            out[ph][k]=row
        for key,ref in [('5/fixed/pure','base'),('5/fixed/pure','5/fixed/quarter'),('5/fixed/pure','5/union/pure'),('5/fixed/pure','5/equal/pure'),('5/fixed/pure','local_full'),('5/fixed/pure','local_promote')]:
            diff=(data[key]-data[ref])[:,:2]*100
            low,high=np.quantile(diff[idx].mean(1),[.025,.975],axis=0)
            out[ph][key].setdefault('contrasts',{})[ref]=np.stack([diff.mean(0),low,high],axis=1).tolist()
    return out

if __name__=='__main__':
    import torch,transfer_collect as dense
    torch.set_num_threads(1)
    q,g,state,p=dense.load_roles()
    names=dict(clean='clean',heavy='rect',heavy_vertical='vertical',texture='texture')
    parts,tokens,features,ids=dense.replay_embeddings(q,g,state,p,conditions=tuple(names))
    gt=norm(tokens['stage3'])
    edges=nearest(features['combined'].numpy())
    v={name:evaluate(parts[ph],gt,edges,ids) for ph,name in names.items()}
    print(json.dumps(dict(role='calibration',seed=state['config']['seed'],step=state['progress']['steps'],n=len(q),gallery=len(g),results=summarize(v)),allow_nan=False))
