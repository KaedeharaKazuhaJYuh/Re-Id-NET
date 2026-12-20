"""Development diagnostics. Labels only construct controls or score frozen rankings."""
import sys,json
from pathlib import Path
import numpy as np
import fixed_eval as f
from override_eval import choose,promote,BINS
DRAWS=4
ARMS=('global_soft','local_soft','adaptive','entropy','spatial','joint','fixed','soft')
CONDITIONS=('raw','prefilter','eligible','n60_id20','n60_id60','n120_id20','n120_id60')
FIELDS=('n','switch','wins','losses','hits','ap_sum','filtered')
def entropy(x):
    z=(x-x.max())/.05
    p=np.exp(z.astype(float))
    p/=p.sum()
    return float(-p@np.log(p.clip(1e-300))/np.log(len(x)))

def rank(s,local,cells,a,b,e):
    pool=f.pool_for(a,b,e,200)
    g=e[0]
    j=pool[local[pool].argmax()]
    h,group=choose(s,local,pool)
    # Same stable order and weights as tier_eval.decisions, only two weights needed.
    def order(weight):
        z=(1-weight)*s[pool]+weight*local[pool]
        return pool[np.argsort(-z,kind='stable')]
    tail=order(.5)
    soft=e.copy()
    slots=np.isin(e,pool)
    soft[slots]=tail
    fixed=order(.9)[0]
    frozen=e.copy()
    frozen[slots]=promote(fixed,tail)
    hg,hl=entropy(s[pool]),entropy(local[pool])
    votes=int((cells[j]>cells[g]).sum())
    confident=hl<hg
    consistent=votes>=6
    heads=(g,j,h,j if confident else g,j if consistent else g,
           j if confident and consistent else g,fixed,soft[0])
    return soft,heads,group,(hg,hl,votes,len(pool)),frozen

def controls(g,valid,pos,y):
    positives=np.flatnonzero(pos)
    ids,counts=np.unique(g[valid&~pos],return_counts=True)
    ids=ids[counts>=6]
    if len(ids)<60:return
    rng=np.random.default_rng(1219+int(y))
    members={k:np.flatnonzero((g==k)&valid) for k in ids}
    for _ in range(DRAWS):
        pp=rng.choice(positives)
        block=np.stack([rng.choice(members[k],6,replace=False) for k in rng.choice(ids,60,replace=False)])
        for n in (60,120):
            for u in (20,60):
                yield f'n{n}_id{u}',np.sort(np.r_[pp,block[:u,:n//u].ravel()])

def evaluate(scores,q,t,ids,global_q,global_g):
    pid,cam,g,gcam=ids
    if len(set(pid))!=len(pid) or q.shape[1]!=8 or not np.allclose(f.unit(global_q)@f.unit(global_g).T,scores['equal'],rtol=0,atol=5e-6):
        raise ValueError('feature alignment')
    sums=np.zeros((len(CONDITIONS),len(BINS),len(ARMS),len(FIELDS)))
    features=np.zeros((len(CONDITIONS),len(BINS),4))
    for i,y in enumerate(pid):
        valid=(g>=0)&~((g==y)&(gcam==cam[i]))
        pos=valid&(g==y)
        if not pos.any():raise ValueError('no positive')
        cells=(t*q[i]).sum(2)
        local=cells.mean(1)
        s=scores['equal'][i]
        scores_i=(scores['backbone'][i],scores['fusion'][i],s)
        def run(ix):
            a,b,e=[ix[np.argsort(-v[ix],kind='stable')] for v in scores_i]
            soft,heads,group,info,frozen=rank(s,local,cells,a,b,e)
            cache={k:f.metric(promote(k,soft),valid,pos) for k in set(heads)}
            ref=cache[heads[0]][0]
            stats=[]
            for name,k in zip(ARMS,heads):
                hit,ap,filtered=f.metric(frozen,valid,pos) if name=='fixed' else cache[k]
                stats.append([1,k!=heads[0],hit>ref,hit<ref,hit,ap,filtered])
            return BINS.index(group),stats,info
        def add(name,result):
            b,stats,info=result
            c=CONDITIONS.index(name)
            sums[c,b]+=stats
            features[c,b]+=info
        raw=run(np.arange(len(g)))
        add('raw',raw)
        add('prefilter',raw if valid.all() else run(np.flatnonzero(valid)))
        eligible=False
        for name,ix in controls(g,valid,pos,y):
            if not eligible:add('eligible',raw);eligible=True
            add(name,run(ix))
    return dict(stats=sums.tolist(),features=features.tolist())

def aggregate(parts):
    return dict(means=parts,arms=ARMS,conditions=CONDITIONS,fields=FIELDS,bins=BINS,draws=DRAWS)

if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    ds,seed=sys.argv[1],int(sys.argv[2])
    f.step=int(Path('/control/step.txt').read_text())
    f.evaluate=evaluate
    f.aggregate=aggregate
    f.benchmark=lambda *args:{}
    result=f.market() if ds=='market' else f.prcc(seed)
    print(json.dumps(dict(step=f.step,dataset=ds,seed=seed,**result),allow_nan=False))
