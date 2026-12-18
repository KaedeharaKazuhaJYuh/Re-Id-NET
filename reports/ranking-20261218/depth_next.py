"""Development only. Controlled galleries use labels only to construct samples."""
import numpy as np
from variable_k import ap
from promotion import norm
from suite_eval import routes
import json,sys
from pathlib import Path

DEPTH=(5,20,50,75,100,150,200)
DRAWS=10
def score(pos,valid,order,pool):
    y=pos[order[valid[order]]]
    return [float(y[0]),ap(y),float(pos[pool].any()),len(pool)]

def pools(a,b,e,k):
    return np.unique(np.r_[a[:k],b[:k],e[0]])

def rank(e,pool,local,global_score,method):
    # Raw ranking sees neither identity, camera, nor visibility labels.
    if method=='soft':
        ix=np.flatnonzero(np.isin(e,pool))
        v=.5*global_score[pool]+.5*local[pool]
        order=e.copy()
        order[ix]=pool[np.argsort(-v,kind='stable')]
        return order
    w=pool[local[pool].argmax()]
    if method=='risk':
        # Require local improvement to exceed the observed global deficit.
        if local[w]-local[e[0]]<=global_score[e[0]]-global_score[w]:return e
    return np.r_[w,e[e!=w]]

def controls(g,pos,valid,pid):
    rng=np.random.default_rng(1216+int(pid))
    positives=np.flatnonzero(pos)
    ids,counts=np.unique(g[valid&~pos],return_counts=True)
    ids=ids[counts>=6]
    if len(positives)<3 or len(ids)<60:return
    groups=np.stack([rng.choice(np.flatnonzero((g==x)&valid),6,replace=False) for x in ids])
    for draw in range(DRAWS):
        p=rng.choice(positives,3,replace=False)
        chosen=groups[rng.choice(len(groups),60,replace=False)]
        chosen=np.take_along_axis(chosen,rng.random(chosen.shape).argsort(1),1)
        for n in (60,120):
            for u in (20,60):
                neg=chosen[:u,:n//u].ravel()
                for count in (1,3):
                    yield f'n{n}_id{u}_p{count}',np.sort(np.r_[neg,p[:count]])

def evaluate(scores,q,t,ids):
    pid,cam,g,gcam=ids
    a,b,e,depth=routes(scores)
    if len(set(pid))!=len(pid):raise ValueError('identity duplicates')
    values={};small={};events={}
    for i,y in enumerate(pid):
        valid=(g>=0)&~((g==y)&(gcam==cam[i]))
        pos=valid&(g==y)
        if not pos.any():raise ValueError('no positive')
        # Calculate local scores once for all counterfactual pools.
        local=(t*q[i]).sum(2).mean(1)
        s=scores['equal'][i]
        base=score(pos,valid,e[i],e[i])
        row={'0':base}
        for k in DEPTH:
            pool=pools(a[i],b[i],e[i],k)
            for mode in ('one','soft','risk'):
                key=str(k) if mode=='one' else mode+str(k)
                row[key]=score(pos,valid,rank(e[i],pool,local,s,mode),pool)
        agree=depth['adaptive'][i]==5
        row['adaptive']=row['5' if agree else '20']
        row['guard']=base if agree else row['20']
        for key,v in row.items():
            values.setdefault(key,[]).append(v)
            for ref in ('0','5','50'):
                u=row[ref]
                bucket=events.setdefault(key+'/'+ref,np.zeros((4,3),int))
                bucket[int(2*u[2]+v[2]),1+int(v[0]-u[0])]+=1
        for name in ('agree','disagree'):
            if agree==(name=='agree'):
                for key in ('adaptive','5','20','guard'):
                    events.setdefault(name+'/'+key,np.zeros(3,int))[1+int(row[key][0]-base[0])]+=1
        for label,ix in controls(g,pos,valid,y):
            aa,bb,ee=[ix[np.argsort(-scores[k][i,ix],kind='stable')] for k in ('backbone','fusion','equal')]
            for k in (0,5,20,50):
                pool=pools(aa,bb,ee,k) if k else ee
                order=rank(ee,pool,local,s,'one') if k else ee
                small.setdefault(label+'/'+str(k),[]).append(score(pos,valid,order,pool) if k else score(pos,valid,order,pool)[:3]+[0])
    order=np.argsort(pid)
    arr={k:np.array(v)[order] for k,v in values.items()}
    arr['0'][:,3]=0
    arr['guard'][:,3]=np.where(depth['guard'][order]==0,0,arr['guard'][:,3])
    return arr,{k:v.tolist() for k,v in events.items()},{k:[len(v),*np.mean(v,axis=0).tolist()] for k,v in small.items()}

def aggregate(parts):
    raw={p:v[0] for p,v in parts.items()}
    pooled={k:np.mean([r[k] for r in raw.values()],0) for k in next(iter(raw.values()))}
    means={p:{k:v.mean(0).tolist() for k,v in r.items()} for p,r in dict(raw,pooled=pooled).items()}
    n=len(pooled['0'])
    idx=np.random.default_rng(1216).integers(n,size=(10000,n))
    ci={}
    for k in DEPTH:
        for key,ref in [(str(k),'5'),(str(k),'50'),('risk'+str(k),str(k)),('soft'+str(k),str(k))]:
            if key==ref:continue
            d=(pooled[key]-pooled[ref])[:,:2]*100
            ci[key+'/'+ref]=np.vstack([d.mean(0),np.quantile(d[idx].mean(1),[.025,.975],axis=0)]).T.tolist()
    return dict(means=means,paired=ci,events={k:v[1] for k,v in parts.items()},controlled={k:v[2] for k,v in parts.items()})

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
