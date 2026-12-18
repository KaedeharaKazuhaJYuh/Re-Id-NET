"""Separate the first candidate from the remaining candidate slots."""
from collections import Counter
from pathlib import Path
import json,sys
import numpy as np
from promotion import norm
from variable_k import ap
from suite_eval import routes
from rank_envelope import reachable

DEPTH=(5,20,150,200)
WEIGHTS=tuple(range(11))
ARMS=('one','gate','route')+tuple(f'{m}{w}' for m in ('soft','local_tail','head') for w in WEIGHTS)
def contrasts():
    for k in DEPTH:
        for left,right in [('local_tail5','one'),('local_tail5','soft5'),('gate','soft5'),('gate','one'),('route','soft5')]:
            yield f'{k}/{left}',f'{k}/{right}'
        for a in ('one','soft5','local_tail5','gate','route'):
            yield f'{k}/{a}','base'

def pool_for(a,b,e,k):
    return np.unique(np.r_[a[:k],b[:k],e[0]])

def decisions(e,pool,s,l,agree):
    # Stable tie order is the original gallery index. No labels or masks.
    slots=np.flatnonzero(np.isin(e,pool))
    order={}
    for w in WEIGHTS:
        weight=w/10
        score=(1-weight)*s[pool]+weight*l[pool]
        order[w]=pool[np.argsort(-score,kind='stable')]
    def assemble(h,t):
        head=order[h][0]
        tail=order[t]
        ranked=e.copy()
        ranked[slots]=np.r_[head,tail[tail!=head]]
        return ranked
    w=order[10][0]
    yield 'one',np.r_[w,e[e!=w]]
    # Require the local winner to remain first under a 20% global contribution.
    yield 'gate',assemble(10 if w==order[8][0] else 5,5)
    yield 'route',assemble(5 if agree else 10,5)
    for j in WEIGHTS:
        yield 'soft'+str(j),assemble(j,j)
        yield 'local_tail'+str(j),assemble(10,j)
        yield 'head'+str(j),assemble(j,5)

def metric(order,valid,pos):
    hits=pos[order[valid[order]]]
    return (float(hits[0]),ap(hits),float(not valid[order[0]]))

def evaluate(scores,q,t,ids):
    pid,cam,g,gcam=ids
    a,b,e,_=routes(scores)
    if len(set(pid))!=len(pid):raise ValueError('duplicate ids')
    values={};events={};added=Counter()
    for i,y in enumerate(pid):
        valid=(g>=0)&~((g==y)&(gcam==cam[i]));pos=(g==y)&valid
        if not pos.any():raise ValueError('no positive')
        local=(t*q[i]).sum(2).mean(1)
        s=scores['equal'][i]
        if not np.isfinite(local).all():raise ValueError('nonfinite')
        base=metric(e[i],valid,pos)
        values.setdefault('base',[]).append((*base,0))
        for k in DEPTH:
            pool=pool_for(a[i],b[i],e[i],k)
            covered=pos[pool].any()
            if k==5:small=covered
            bucket='both' if small else 'added' if covered else 'neither'
            for arm,order in decisions(e[i],pool,s,local,a[i,0]==b[i,0]):
                key=f'{k}/{arm}'
                m=metric(order,valid,pos)
                values.setdefault(key,[]).append((*m,len(pool)))
                if k==5 and arm=='one':ref=m
                if arm in ('one','soft5','local_tail5','gate','route'):
                    events.setdefault(key,np.zeros((3,3),int))[('both','added','neither').index(bucket),1+int(m[0]-ref[0])]+=1
                if k==200 and bucket=='added' and arm=='one':
                    w=order[0]
                    added['total']+=1
                    if pos[w]:cause='positive_first'
                    elif not valid[w]:cause='filtered_first'
                    elif w==e[i,0]:cause='global_incumbent'
                    elif w in pool_for(a[i],b[i],e[i],5):cause='other_old_negative'
                    else:cause='new_negative'
                    added[cause]+=1
                    added['post_filter_hit']+=int(m[0])
                    added['baseline_hit']+=int(ref[0])
                    added['can_win_raw']+=int(reachable(s[pool],local[pool],pos[pool]))
                    good=pool[valid[pool]]
                    added['can_win_valid']+=int(reachable(s[good],local[good],pos[good]))
                    added['first_positive_rank_sum']+=1+int((local[good]>local[good[pos[good]]].max()).sum())
    ix=np.argsort(pid)
    return ({key:np.array(v)[ix] for key,v in values.items()},
            {k:x.tolist() for k,x in events.items()},dict(added))

def aggregate(parts):
    raw={p:v[0] for p,v in parts.items()}
    pooled={k:np.mean([d[k] for d in raw.values()],axis=0) for k in next(iter(raw.values()))}
    means={ph:{k:x.mean(0).tolist() for k,x in r.items()} for ph,r in dict(raw,pooled=pooled).items()}
    n=len(pooled['base'])
    idx=np.random.default_rng(1218).integers(n,size=(10000,n))
    # Same identity resample across all conditions and methods.
    counts=np.stack([np.bincount(i,minlength=n) for i in idx])/n
    pairs=list(contrasts())
    delta=np.stack([(pooled[l]-pooled[r])[:,:2]*100 for l,r in pairs],axis=1)
    sample=(counts@delta.reshape(n,-1)).reshape(len(idx),len(pairs),2)
    ci=np.stack([delta.mean(0),*np.quantile(sample,[.025,.975],axis=0)],axis=-1)
    return dict(means=means,paired={l+' vs '+r:x.tolist() for (l,r),x in zip(pairs,ci)},
                events={p:v[1] for p,v in parts.items()},added={p:v[2] for p,v in parts.items()})

def market():
    import transfer_collect as dense
    print('Checking Market checkpoint and calibration set',flush=True)
    q,g,state,prior=dense.load_roles()
    print('Extracting gallery and query features',flush=True)
    names=dict(clean='clean',heavy='rect',heavy_vertical='vertical',texture='texture')
    v,t,_,ids=dense.replay_embeddings(q,g,state,prior,conditions=tuple(names))
    gt=norm(t['stage3'])
    parts={};timing={}
    for key,ph in names.items():
        print('Evaluating',ph,flush=True)
        qt=norm(v[key]['tokens']['stage3'])
        parts[ph]=evaluate(v[key]['scores'],qt,gt,ids)

    return dict(aggregate(parts),timing=timing)

def prcc(seed):
    import torch,run_frozen_prcc_ab_packed as runner
    old=runner.base.ReID
    tokens=[]
    def capture(*args,**kwargs):
        model=old(*args,**kwargs)
        def hook(m,inp,out):
            tokens.append(torch.nn.functional.adaptive_avg_pool2d(out[2].float(),(4,2)).flatten(2).transpose(1,2).detach().cpu())
        model.backbone.register_forward_hook(hook)
        return model
    runner.base.ReID=capture
    original=runner.metric.evaluate_prcc_ab
    def audit(data):
        report=original(data)
        if seed==29 and step==120 and json.loads(json.dumps(report))!=json.loads(Path('/control/reference.json').read_text(encoding='utf-8-sig'))['report']['results']:
            raise ValueError('PRCC baseline')
        t=norm(torch.cat(tokens).numpy());offset=0;parts={};people=None
        for direction,d in data.items():
            q,g=d['query_ids'],d['gallery_ids']
            if people is not None and set(q)!=people:raise ValueError('unpaired identities')
            people=set(q)
            ids=q,np.zeros_like(q),g,np.ones_like(g)
            gt=t[offset:offset+len(g)];offset+=len(g)
            for ph in ('clean','rect','vertical','clean_repeat'):
                if ph!='clean_repeat':
                    parts[direction+'/'+ph]=evaluate(d[ph],t[offset:offset+len(q)],gt,ids)
                offset+=len(q)
        if offset!=len(t):raise ValueError('token alignment')
        return aggregate(parts)
    runner.metric.evaluate_prcc_ab=audit
    print('Checking PRCC inputs',flush=True)
    rows,state=runner.setup()
    print('Extracting both PRCC directions',flush=True)
    return runner.run(rows,state)[0]

if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    dataset,seed=sys.argv[1],int(sys.argv[2])
    step=int(Path('/control/step.txt').read_text())
    result=market() if dataset=='market' else prcc(seed)
    print(json.dumps(dict(step=step,dataset=dataset,seed=seed,device=torch.cuda.get_device_name(),**result),allow_nan=False))
