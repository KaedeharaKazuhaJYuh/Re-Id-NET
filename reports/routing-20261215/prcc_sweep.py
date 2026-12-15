"""PRCC A/B, fixed model. Only aggregate results leave the container."""
import numpy as np
import json
from pathlib import Path
KS=(5,10,20,50,100)
PH=('clean','rect','vertical')

def profile(d):
    g,q=map(np.asarray,(d['gallery_ids'],d['query_ids']))
    if len(set(q))!=len(q) or set(q)!=set(g) or min(g)<0:raise ValueError('labels')
    record={}
    for phase in PH:
        scores=d[phase]
        for key in ('backbone','fusion','equal'):
            if scores[key].shape!=(len(q),len(g)) or not np.isfinite(scores[key]).all():raise ValueError('scores')
        a,b,e=[np.argsort(-scores[k],axis=1,kind='stable') for k in ('backbone','fusion','equal')]
        hit=g[e[:,0]]==q
        rows=[]
        if phase=='clean':clean=hit
        errors=clean&~hit
        for k in KS:
            if len(g)<k:raise ValueError('depth')
            pools=[np.unique(np.r_[a[i,:k],b[i,:k],e[i,0]]) for i in range(len(q))]
            count=np.array([len(x) for x in pools])
            distinct=np.array([len(np.unique(g[x])) for x in pools])
            has=np.array([pid in g[x] for pid,x in zip(q,pools)])
            lost=errors&~has
            if k==5:first=lost.copy()
            elif (lost&~prev).any():raise ValueError('non-nested')
            prev=lost.copy()
            # Compare equal scores at each query's actual unique-image budget.
            direct=np.array([pid in g[x[:n]] for pid,x,n in zip(q,e,count)])
            rows.append(dict(k=k,rank1=int(hit.sum()),E=int(errors.sum()),D=int(lost.sum()),W=int((errors&has).sum()),
                recovered_from_D5=int((first&has).sum()),pool_hits=int(has.sum()),mean_size=float(count.mean()),
                mean_distinct=float(distinct.mean()),equal_hits=int(direct.sum()),union_only=int((has&~direct).sum()),
                equal_only=int((direct&~has).sum()),duplicate_negative_slots_on_D=int((count-distinct)[lost].sum())))
        record[phase]=rows
    return record

def matched(data,reps=100):
    keys=['A\u2192B','B\u2192A']
    a,b=[data[k] for k in keys]
    ids=sorted(a['query_ids'])
    if set(ids)!=set(b['query_ids']):raise ValueError('unpaired')
    groups=[[np.flatnonzero(d['gallery_ids']==i) for i in ids] for d in (a,b)]
    sizes=[min(len(x),len(y)) for x,y in zip(*groups)]
    if min(sizes)<1:raise ValueError('missing')
    rng=np.random.default_rng(20261215)
    values=[]
    for d,pools in zip((a,b),groups):
        g=d['gallery_ids']
        keep=np.zeros((reps,len(g)),bool)
        for row in keep:
            for pool,n in zip(pools,sizes):
                row[pool if len(pool)==n else rng.choice(pool,n,replace=False)]=True
        hit=np.empty((reps,len(PH),len(ids)),bool)
        for h,phase in enumerate(PH):
            order=np.argsort(-d[phase]['equal'],axis=1,kind='stable')
            for j,i in enumerate(np.argsort(d['query_ids'])):
                x=order[i]
                hit[:,h,j]=g[x[keep[:,x].argmax(1)]]==ids[j]
        values.append(hit)
    boot=np.random.default_rng(20261216).integers(len(ids),size=(10000,len(ids)))
    out={}
    for h,phase in enumerate(PH):
        x,y=[v[:,h].astype(float) for v in values]
        diff=(y-x)*100
        out[phase]=dict(ab_pct=float(x.mean()*100),ba_pct=float(y.mean()*100),gap_pp=float(diff.mean()),
            draw_range95=np.quantile(diff.mean(1),[.025,.975]).tolist(),
            fixed_draw_identity_ci95=np.quantile(diff.mean(0)[boot].mean(1),[.025,.975]).tolist())
    return dict(gallery=sum(sizes),draws=reps,seed=20261215,phases=out)

if __name__=='__main__':
    import run_frozen_prcc_ab_packed as runner
    original=runner.metric.evaluate_prcc_ab
    def diagnostic(data):
        report=original(data)
        ref=json.loads(Path('/control/reference.json').read_text(encoding='utf-8-sig'))['report']['results']
        if json.loads(json.dumps(report,allow_nan=False))!=ref:raise ValueError('baseline changed')
        result={k:profile(d) for k,d in data.items()}
        for k,d in result.items():
            for ph in PH[1:]:
                for stat in ('E','D'):
                    if d[ph][0][stat]!=ref['conditions'][ph]['directions'][k][stat]:raise ValueError('K5 parity')
        return dict(baseline_exact=True,sweep=result,matched=matched(data))
    runner.metric.evaluate_prcc_ab=diagnostic
    runner.main()
