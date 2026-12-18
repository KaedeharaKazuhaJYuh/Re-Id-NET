"""Separate candidate selection from a single promotion. No identity input to either rule."""
import numpy as np
from variable_k import nearest,select,ap,PH
from pathlib import Path
import json
DEPTH=(3,5,10,20,30,50,100)
ARMS=('union','fixed','mutual')
def choose(a,b,e,k,edges):
    pool=np.unique(np.r_[a[:k],b[:k],e[0]])
    n=len(pool)
    flag=np.zeros(len(e),bool);flag[pool]=True
    order=np.r_[e[flag[e]],e[~flag[e]]]
    return dict(union=order[:n],**{name:select(order[:4*n],n,max(1,n//5),graph) for name,graph in edges.items()})

def verify(base,q,g,ix):
    # Preserve original gallery tie order for the verifier.
    ix=np.sort(ix)
    sims=(q[None,:,:]*g[ix]).sum(2)
    grid=sims.mean(1)
    trim=np.partition(sims,2,axis=1)[:,2:].mean(1)
    a,b=[int(ix[np.argmax(.75*base[ix]+.25*s)]) for s in (grid,trim)]
    return a,b

def promote(e,w):
    return np.r_[w,e[e!=w]]

def norm(x):
    if not np.isfinite(x).all():raise ValueError('tokens')
    return x/np.maximum(np.linalg.norm(x,axis=2,keepdims=True),1e-10)

def evaluate(d,edges,gt,qt):
    g=d['gallery_ids'];q=d['query_ids'];gt=norm(gt)
    if len(set(q))!=len(q) or set(q)!=set(g):raise ValueError('ids')
    result={}
    for ph in PH:
        t=norm(qt[ph]);s=d[ph]
        rows={}
        for i,pid in enumerate(q):
            a,b,e=[np.argsort(-s[key][i],kind='stable') for key in ('backbone','fusion','equal')]
            # Image-level disagreement only. No access to identity or mask.
            route=5 if a[0]==b[0] else 20
            pos=g==pid;ref=int(pos[e[0]]);initial=ap(pos[e])
            for k in DEPTH:
                pools=choose(a,b,e,k,edges)
                for arm,ix in pools.items():
                    winner,trim=verify(s['equal'][i],t[i],gt,ix)
                    if len(ix)!=len(pools['union']) or e[0]!=ix[0]:raise ValueError('pool')
                    for mode,w in [('grid',winner),('agree',winner if winner==trim else e[0])]:
                        final=promote(e,w)
                        hit=int(pos[w]);new=int(not pos[pools['union']].any() and pos[ix].any())
                        row=[len(ix),ref,int(pos[ix].any()),hit,hit-ref,ap(pos[final])-initial,
                             int(w!=e[0]),new,new*hit,int(pos[pools['union']].any() and not pos[ix].any()),int(k==20)]
                        for tag in ([str(k),'adaptive'] if route==k else [str(k)]):
                            rows.setdefault('/'.join([tag,arm,mode]),[]).append(row)
        result[ph]={key:np.asarray(v)[np.argsort(q)] for key,v in rows.items()}
    return result

def report(data,reps=10000):
    left,right=data.values()
    n=len(next(iter(left['clean'].values())))
    idx=np.random.default_rng(20261216).integers(n,size=(reps,n))
    def interval(v):
        return np.quantile(v[idx].mean(1)*100,[.025,.975]).tolist()
    result={}
    for ph in PH:
        result[ph]={}
        for key,x in left[ph].items():
            k,arm,mode=key.split('/')
            vals=[x,right[ph][key]]
            z=np.stack(vals).mean(0)
            sums=np.stack(vals).sum((0,1))
            row=dict(zip(('slots','baseline','coverage','hits','net','ap_delta_sum','flips','extra_coverage','extra_correct','dropped','deep'),sums.tolist()))
            row['wins']=sum(int((v[:,4]>0).sum()) for v in vals)
            row['losses']=sum(int((v[:,4]<0).sum()) for v in vals)
            row['map_pp']=float(z[:,5].mean()*100)
            row['rank1_ci']=interval(z[:,4]);row['map_ci']=interval(z[:,5])
            ukey='/'.join([k,'union',mode])
            delta=z[:,3]-(left[ph][ukey][:,3]+right[ph][ukey][:,3])/2
            row['vs_union_ci']=interval(delta)
            if k=='adaptive':
                random=np.zeros(6)
                for ds,v in zip((left,right),vals):
                    small,big=[ds[ph]['/'.join([j,arm,mode])] for j in ('5','20')]
                    p=(v[:,0].sum()-small[:,0].sum())/(big[:,0].sum()-small[:,0].sum())
                    random+=(small[:,:6]*(1-p)+big[:,:6]*p).sum(0)
                row['matched_random_hits']=float(random[3])
                row['matched_random_coverage']=float(random[2])
            result[ph][key]=row
    return result

if __name__=='__main__':
    import torch,run_frozen_prcc_ab_packed as runner
    old=runner.base.ReID
    feats=[];tokens=[]
    def spatial(m,inp,out):
        tokens.append(torch.nn.functional.adaptive_avg_pool2d(out[2].float(),(4,2)).flatten(2).transpose(1,2).detach().cpu())
    def capture(*args,**kwargs):
        model=old(*args,**kwargs)
        def hook(m,inp,out):feats.append(out['retrieval']['combined'].detach().cpu())
        model.backbone.register_forward_hook(spatial)
        model.register_forward_hook(hook)
        return model
    original=runner.metric.evaluate_prcc_ab
    def diagnostic(data):
        original_report=original(data)
        ref=json.loads(Path('/control/reference.json').read_text(encoding='utf-8-sig'))['report']['results']
        if json.loads(json.dumps(original_report,allow_nan=False))!=ref:raise ValueError('baseline drift')
        f=torch.cat(feats);t=torch.cat(tokens).numpy();offset=0;result={}
        for key,d in data.items():
            n=len(d['query_ids']);m=len(d['gallery_ids'])
            gt=t[offset:offset+m];qt={};gf=f[offset:offset+m];offset+=m
            for phase in (*PH,'clean_repeat'):
                if phase in PH:
                    qt[phase]=t[offset:offset+n]
                    sim=runner.base.p.score(f[offset:offset+n],gf)
                    if np.max(abs(sim-d[phase]['equal']))>2e-6:raise ValueError('hook drift')
                offset+=n
            result[key]=evaluate(d,nearest(gf.numpy()),gt,qt)
        if offset!=len(f):raise ValueError('hook length')
        return dict(baseline_exact=True,promotion=report(result))
    runner.base.ReID=capture
    runner.metric.evaluate_prcc_ab=diagnostic
    runner.main()

