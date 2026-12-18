"""Query-only routing. Labels are consulted after every ranking decision."""
import json,sys,time
from pathlib import Path
import numpy as np
from variable_k import ap
from promotion import norm

KS=(0,5,8,10,12,15,20,25,30,50)
ROUTES=('adaptive','guard','margin','confidence','entropy','continuous')
PRIMARY=('adaptive','guard','continuous','adaptive_weighted','guard_weighted')
REFS=('0','5','8','10','12','15','20','25','30','50','margin','confidence','entropy','adaptive','guard')

def routes(scores):
    a,b,e=[np.argsort(-scores[k],axis=1,kind='stable') for k in ('backbone','fusion','equal')]
    n=len(e)
    agree=a[:,0]==b[:,0]
    out={str(k):np.full(n,k) for k in KS}
    out.update(adaptive=np.where(agree,5,20),guard=np.where(agree,0,20))
    s=np.take_along_axis(scores['equal'],e[:,:50],axis=1).astype(float)
    if not np.isfinite(s).all():raise ValueError('scores')
    logits=(s-s[:,:1])/.05
    p=np.exp(logits);p/=p.sum(1,keepdims=True)
    # Match deep-routing frequency per batch, without using ground truth.
    for key,u in [('confidence',-s[:,0]),('margin',s[:,1]-s[:,0]),('entropy',-(p*np.log(np.maximum(p,1e-30))).sum(1))]:
        deep=np.argsort(-u,kind='stable')[:int((~agree).sum())]
        out[key]=np.full(n,5);out[key][deep]=20
    overlap=np.array([len(set(x[:10])&set(y[:10]))/10 for x,y in zip(a,b)])
    out['continuous']=np.rint(5+15*(1-overlap)).astype(int)
    for key in ('5','20','adaptive','guard','continuous'):
        out[key+'_weighted']=out[key]
    return a,b,e,out

def evaluate(scores,q,t,ids):
    pid,cam,gid,gcam=ids
    a,b,e,depth=routes(scores)
    if len(set(pid))!=len(pid) or len(pid)!=len(e):raise ValueError('query alignment')
    out={k:[] for k in depth}
    for i,y in enumerate(pid):
        valid=(gid>=0)&~((gid==y)&(gcam==cam[i]))
        pos=(gid==y)&valid
        if not pos.any():raise ValueError('empty positive')
        cache={}
        for key,ks in depth.items():
            k=int(ks[i])
            if k not in cache:
                if not k:cache[k]=(e[i,0],e[i,0],0)
                else:
                    pool=np.unique(np.r_[a[i,:k],b[i,:k],e[i,0]])
                    sim=(t[pool]*q[i]).sum(2)
                    # Reliability proxy shared by candidates, not oracle mask access.
                    weight=np.exp((sim.mean(0)-sim.mean(0).max())/.15)
                    cache[k]=(pool[sim.mean(1).argmax()],pool[(sim@weight).argmax()],len(pool))
            w=cache[k][int(key.endswith('_weighted'))]
            order=np.r_[w,e[i,e[i]!=w]]
            hits=pos[order[valid[order]]]
            out[key].append([float(hits[0]),ap(hits),cache[k][2],k])
    ix=np.argsort(pid)
    return {key:np.asarray(v)[ix] for key,v in out.items()}

def aggregate(parts):
    keys=list(next(iter(parts.values())))
    pooled={k:np.mean([v[k] for v in parts.values()],axis=0) for k in keys}
    res={ph:{k:v.mean(0).tolist() for k,v in d.items()} for ph,d in dict(parts,pooled=pooled).items()}
    idx=np.random.default_rng(20261216).integers(len(pooled['0']),size=(10000,len(pooled['0'])))
    contrasts={}
    for name in PRIMARY:
        for ref in REFS:
            if name==ref:continue
            delta=(pooled[name]-pooled[ref])[:,:2]*100
            ci=np.quantile(delta[idx].mean(1),[.025,.975],axis=0)
            contrasts[name+'/'+ref]=np.vstack((delta.mean(0),ci)).T.tolist()
    return dict(means=res,paired=contrasts)

def bench(q,t,scores):
    import torch
    a,b,e,depth=routes(scores)
    g=torch.as_tensor(t,device='cuda')
    x=torch.as_tensor(q,device='cuda')
    report={}
    for name in ('5','20','adaptive','guard','continuous','adaptive_weighted'):
        pools=[torch.as_tensor(np.unique(np.r_[a[i,:k],b[i,:k],e[i,0]]),device='cuda') if k else None for i,k in enumerate(depth[name])]
        def run():
            for i,ix in enumerate(pools):
                if ix is None:continue
                sim=(g.index_select(0,ix)*x[i]).sum(2)
                if name.endswith('_weighted'): (sim@torch.softmax(sim.mean(0)/.15,0)).argmax()
                else: sim.mean(1).argmax()
        run();torch.cuda.synchronize()
        base=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        times=[]
        for _ in range(10):
            start=time.perf_counter();run();torch.cuda.synchronize()
            times.append((time.perf_counter()-start)*1000/len(q))
        report[name]=[float(np.median(times)),float(np.percentile(times,95)),torch.cuda.max_memory_allocated()-base]
    return report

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
        timing[ph]=bench(qt,gt,v[key]['scores'])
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
        if seed==29 and json.loads(json.dumps(report))!=json.loads(Path('/control/reference.json').read_text(encoding='utf-8-sig'))['report']['results']:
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
    result=market() if dataset=='market' else prcc(seed)
    print(json.dumps(dict(dataset=dataset,seed=seed,device=torch.cuda.get_device_name(),**result),allow_nan=False))
