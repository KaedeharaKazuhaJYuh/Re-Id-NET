"""Market calibration only. Rank first, apply protocol exclusions only for evaluation."""
from collections import Counter
import json
import numpy as np
from transfer_grid import PH, DEPTH, norm, nearest, choose, ap

def plans(scores, local, edges):
    a,b,e = [np.argsort(-scores[k],kind='stable') for k in ('backbone','fusion','equal')]
    agree = a[0] == b[0]
    for k in DEPTH:
        depth = (5 if agree else 20) if k=='adaptive' else k
        pools = choose(a,b,e,depth,edges)
        for arm in ('union','fixed'):
            ix = np.sort(pools[arm])
            ranked = ix[np.argsort(-local[ix],kind='stable')]
            for mode,n in [('one',1),('two',2),('guard',0 if agree else 1)]:
                head = ranked[:n]
                order = np.r_[head,e[~np.isin(e,head)]]
                yield str(k),arm,mode,order,ix,e

def metrics(order,pool,valid,pos):
    y=pos[order[valid[order]]]
    return [int(y[0]),ap(y),int(pos[pool].any()),int(not valid[order[0]])]

def audit(v,gt,edges,ids):
    q,c,g,d=ids
    t=norm(v['tokens']['stage3'])
    values={}
    counts={str(k):Counter() for k in DEPTH}
    for i,pid in enumerate(q):
        valid=(g>=0)&~((g==pid)&(c[i]==d))
        pos=valid&(g==pid)
        if not pos.any(): raise ValueError('query without match')
        local=(gt*t[i][None,:,:]).sum(2).mean(1)
        union={}
        for k,arm,mode,order,pool,e in plans({key:s[i] for key,s in v['scores'].items()},local,edges):
            row=metrics(order,pool,valid,pos)
            values.setdefault('/'.join((k,arm,mode)),[]).append(row)
            if mode!='one': continue
            if arm=='union':
                union[k]=row
                if k=='5': values.setdefault('base',[]).append(metrics(e,e,valid,pos))
                continue
            u=union[k]
            if row[0]!=u[0]:
                direction='win' if row[0] else 'loss'
                cause='coverage' if row[2]!=u[2] else 'both' if row[2] else 'neither'
                filtered='fixed_filtered' if row[3] else 'union_filtered' if u[3] else 'valid'
                counts[k][f'{direction}/{cause}/{filtered}']+=1
            if row[2]!=u[2]:
                counts[k]['added' if row[2] else 'removed']+=1
    return {k:np.array(x) for k,x in values.items()},counts

def summary(data,reps=10000):
    n=len(data['clean']['base'])
    idx=np.random.default_rng(20261215).integers(n,size=(reps,n))
    result={}
    for ph in (*PH,'pooled'):
        table=data[ph] if ph!='pooled' else {k:np.mean([data[p][k] for p in PH],0) for k in data['clean']}
        result[ph]={}
        for k,x in table.items():
            row={'mean':x.mean(0).tolist()}
            result[ph][k]=row
            if k=='base': continue
            depth,arm,mode=k.split('/')
            ref=depth+'/union/one' if mode=='one' else depth+'/'+arm+'/one'
            for key in set(['base',ref])-{k}:
                delta=(x-table[key])[:,:2]*100
                ci=np.quantile(delta[idx].mean(1),[.025,.975],axis=0)
                row[key]=np.vstack([delta.mean(0),ci]).T.tolist()
    return result

if __name__=='__main__':
    import torch,transfer_collect as dense
    torch.set_num_threads(1)
    q,g,state,p=dense.load_roles()
    names=dict(clean='clean',heavy='rect',heavy_vertical='vertical',texture='texture')
    parts,tokens,features,ids=dense.replay_embeddings(q,g,state,p,conditions=tuple(names))
    gt=norm(tokens['stage3'])
    edges=nearest(features['combined'].numpy())
    data={};counts={}
    for ph,name in names.items():
        data[name],counts[name]=audit(parts[ph],gt,edges,ids)
    print(json.dumps(dict(n=len(q),gallery=len(g),seed=state['config']['seed'],step=state['progress']['steps'],
                          results=summary(data),counts=counts),allow_nan=False))
