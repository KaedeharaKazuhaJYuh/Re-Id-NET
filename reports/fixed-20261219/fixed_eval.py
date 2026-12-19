"""Frozen 0.9/0.5 evaluation. Ground truth is confined to metrics and diagnostics."""
import sys,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from promotion import norm
from variable_k import ap
from tier_eval import pool_for,decisions,metric

METHODS=('base','fixed','soft','one','gate','small','aqe','reciprocal','reciprocal_fixed')
def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)

def rerank(q,g,k=20,k2=6,blend=.3):
    # Transductive k-reciprocal encoding including query-query neighbours.
    x=np.vstack([q,g]).astype(np.float32)
    dist=np.maximum(2-2*(x@x.T),0)
    np.fill_diagonal(dist,0)
    dist/=np.maximum(dist.max(1,keepdims=True),1e-12)
    top=np.argsort(dist,axis=1,kind='stable')[:,:k+1].copy()
    def mutual(i,h):
        a=top[i,:h+1]
        return a[(top[a,:h+1]==i).any(1)]
    half=[mutual(i,k//2) for i in range(len(x))]
    v=np.zeros_like(dist)
    for i in range(len(x)):
        neigh=mutual(i,k)
        base=set(neigh);extra=base.copy()
        for j in neigh:
            if len(base.intersection(half[j]))*3>2*len(half[j]):extra.update(half[j])
        ix=sorted(extra or {i})
        w=np.exp(-dist[i,ix]);v[i,ix]=w/w.sum()
    expanded=np.empty_like(v)
    for i,ids in enumerate(top[:,:k2]):expanded[i]=v[ids].mean(0)
    del v
    out=dist[:len(q),len(q):].copy()*blend
    for i in range(len(q)):
        ix=np.flatnonzero(expanded[i])
        overlap=np.minimum(expanded[i,ix,None],expanded[len(q):,ix].T).sum(0)
        out[i]+=(1-blend)*(1-overlap/(2-overlap))
    return np.argsort(out,kind='stable')

def evaluate(scores,q,t,ids,global_q,global_g):
    pid,cam,g,gcam=ids
    if len(set(pid))!=len(pid):raise ValueError('identity alignment')
    x,y=unit(global_q),unit(global_g)
    if not np.allclose(x@y.T,scores['equal'],rtol=0,atol=5e-6):raise ValueError('feature alignment')
    a,b,e=[np.argsort(-scores[k],axis=1,kind='stable') for k in ('backbone','fusion','equal')]
    aqe=np.argsort(-(unit(x+y[e[:,:5]].sum(1))@y.T),axis=1,kind='stable')
    reciprocal=rerank(x,y)
    rows={m:[] for m in METHODS};events=Counter()
    for i,identity in enumerate(pid):
        s=scores['equal'][i];local=(t*q[i]).sum(2).mean(1)
        orders={'base':e[i],'aqe':aqe[i],'reciprocal':reciprocal[i]}
        for k in (20,200):
            pool=pool_for(a[i],b[i],e[i],k)
            d=dict(decisions(e[i],pool,s,local,a[i,0]==b[i,0]))
            if k==20:orders['small']=d['head9']
            else:orders.update(fixed=d['head9'],soft=d['soft5'],one=d['one'],gate=d['gate'])
        # Preserve reciprocal tail and promote the same frozen raw winner.
        head=orders['fixed'][0]
        orders['reciprocal_fixed']=np.r_[head,reciprocal[i,reciprocal[i]!=head]]
        valid=(g>=0)&~((g==identity)&(gcam==cam[i]))
        pos=valid&(g==identity)
        if not pos.any():raise ValueError('missing positive')
        for name,order in orders.items():rows[name].append(metric(order,valid,pos))
        bucket='filtered' if not valid[head] else 'valid'
        for ref in ('base','soft','reciprocal'):
            diff=rows['fixed'][-1][0]-rows[ref][-1][0]
            events[f'{ref}/{bucket}/'+('win' if diff>0 else 'loss' if diff<0 else 'tie')]+=1
        # Label-assisted counterfactual: remove invalids before selecting candidates.
        va,vb,ve=[ix[valid[ix]] for ix in (a[i],b[i],e[i])]
        ix=pool_for(va,vb,ve,200)
        alt=dict(decisions(ve,ix,s,local,False))['head9']
        events['pre_filter_hits']+=int(pos[alt[0]])
        events['raw_filter_hits']+=int(rows['fixed'][-1][0])
        events['winner_changed']+=int(alt[0]!=orders['fixed'][valid[orders['fixed']]][0])
        events['positive_in_pool']+=int(pos[pool].any())
        events['positive_in_top5_local']+=int(pos[pool[np.argsort(-local[pool],kind='stable')[:5]]].any())
    return {k:np.array(v)[np.argsort(pid)] for k,v in rows.items()},dict(events)

def aggregate(parts):
    raw={p:v[0] for p,v in parts.items()}
    pooled={k:np.mean([r[k] for r in raw.values()],0) for k in METHODS}
    means={p:{k:x.mean(0).tolist() for k,x in r.items()} for p,r in dict(raw,pooled=pooled).items()}
    n=len(pooled['base'])
    idx=np.random.default_rng(1219).integers(n,size=(10000,n))
    ci={}
    for ref in METHODS:
        if ref=='fixed':continue
        delta=(pooled['fixed']-pooled[ref])[:,:2]*100
        ci[ref]=np.vstack([delta.mean(0),np.quantile(delta[idx].mean(1),[.025,.975],axis=0)]).T.tolist()
    return dict(means=means,paired=ci,events={k:v[1] for k,v in parts.items()})

def benchmark(model,x,t,g,branches):
    # Batch 1: transformed query resident on GPU, gallery already encoded.
    import torch
    import torch.nn.functional as F
    gallery=[torch.as_tensor(v,device='cuda') for v in branches]
    gt=torch.as_tensor(t,device='cuda')
    glob=F.normalize(torch.as_tensor(g,device='cuda'),dim=1)
    gallery=[F.normalize(v,dim=1) for v in gallery]
    stats={}
    for name,k in [('base',0),('small',20),('fixed',200)]:
        grid=[]
        def capture(m,inp,out):
            grid.append(F.normalize(F.adaptive_avg_pool2d(out[2].float(),(4,2)).flatten(2).transpose(1,2),dim=2))
        handle=model.backbone.register_forward_hook(capture) if k else None
        def run(image):
            f=model(image)['retrieval']
            s=glob@F.normalize(f['combined'],dim=1)[0]
            order=s.argsort(descending=True,stable=True)
            if k:
                a,b=[(v@F.normalize(f[key],dim=1)[0]).argsort(descending=True,stable=True)[:k] for v,key in zip(gallery,('backbone','fusion'))]
                ix=torch.unique(torch.cat([a,b,order[:1]]),sorted=True)
                local=(gt[ix]*grid.pop()).sum(2).mean(1)
                head=(.1*s[ix]+.9*local).argmax()
                tail=(.5*s[ix]+.5*local).argsort(descending=True,stable=True)
                ordered=ix[torch.cat([head.reshape(1),tail[tail!=head]])]
                mask=torch.zeros_like(s,dtype=torch.bool);mask[ix]=True
                order[mask[order]]=ordered
            return order
        try:
            for _ in range(3):run(x[:1])
            torch.cuda.synchronize()
            base=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            times=[]
            for j in range(24):
                start=time.perf_counter();run(x[j%len(x)].unsqueeze(0));torch.cuda.synchronize()
                times.append(1000*(time.perf_counter()-start))
            stats[name]=[float(np.median(times)),float(np.percentile(times,95)),torch.cuda.max_memory_allocated()-base]
        finally:
            if handle is not None:handle.remove()
    return stats

def market():
    import torch,transfer_collect as dense
    print('Checking Market checkpoint and calibration set',flush=True)
    q,g,state,prior=dense.load_roles()
    print('Extracting gallery and query features',flush=True)
    names=dict(clean='clean',heavy='rect',heavy_vertical='vertical',texture='texture')
    old=dense.base.ReID
    models=[];features=[];images=[];hooks=[]
    def capture(*args,**kwargs):
        model=old(*args,**kwargs)
        def save(m,inp,out):
            if sum(len(v) for v in features)==len(g):images.append(inp[0][:24].detach().clone())
            features.append(out['retrieval']['combined'].detach().cpu())
        models.append(model)
        hooks.append(model.register_forward_hook(save))
        return model
    dense.base.ReID=capture
    try:
        v,t,gallery,ids=dense.replay_embeddings(q,g,state,prior,conditions=tuple(names))
    finally:
        dense.base.ReID=old
        for h in hooks:h.remove()
    allf=torch.cat(features).numpy()
    assert len(allf)==len(g)+len(q)*len(names)
    gf=allf[:len(g)]
    offset=len(g)
    gt=norm(t['stage3'])
    parts={};timing={}
    for key,ph in names.items():
        print('Evaluating',ph,flush=True)
        qt=norm(v[key]['tokens']['stage3'])
        parts[ph]=evaluate(v[key]['scores'],qt,gt,ids,allf[offset:offset+len(q)],gf)
        offset+=len(q)
    with torch.inference_mode():
        timing=benchmark(models[0],images[0],gt,gf,[gallery[k].numpy() for k in ('backbone','fusion')])

    return dict(aggregate(parts),timing=timing)

def prcc(seed):
    import torch,run_frozen_prcc_ab_packed as runner
    old=runner.base.ReID
    tokens=[];features=[]
    def capture(*args,**kwargs):
        model=old(*args,**kwargs)
        def hook(m,inp,out):
            tokens.append(torch.nn.functional.adaptive_avg_pool2d(out[2].float(),(4,2)).flatten(2).transpose(1,2).detach().cpu())
        def save(m,inp,out):features.append(out['retrieval']['combined'].detach().cpu())
        model.register_forward_hook(save)
        model.backbone.register_forward_hook(hook)
        return model
    runner.base.ReID=capture
    original=runner.metric.evaluate_prcc_ab
    def audit(data):
        report=original(data)
        if seed==29 and step==120 and json.loads(json.dumps(report))!=json.loads(Path('/control/reference.json').read_text(encoding='utf-8-sig'))['report']['results']:
            raise ValueError('PRCC baseline')
        f=torch.cat(features).numpy()
        t=norm(torch.cat(tokens).numpy());offset=0;parts={};people=None
        for direction,d in data.items():
            q,g=d['query_ids'],d['gallery_ids']
            if people is not None and set(q)!=people:raise ValueError('unpaired identities')
            people=set(q)
            ids=q,np.zeros_like(q),g,np.ones_like(g)
            gf=f[offset:offset+len(g)];gt=t[offset:offset+len(g)];offset+=len(g)
            for ph in ('clean','rect','vertical','clean_repeat'):
                if ph!='clean_repeat':
                    parts[direction+'/'+ph]=evaluate(d[ph],t[offset:offset+len(q)],gt,ids,f[offset:offset+len(q)],gf)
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
