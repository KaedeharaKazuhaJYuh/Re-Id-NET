"""Paired scale and candidate-set ablation. Reuse frozen Blend decisions."""
import json,sys,csv,zipfile,tempfile,hashlib
from pathlib import Path
import numpy as np
import blend_probe as old
from blend_probe import d,f,check,MODES
WEIGHTS=('5_dual_vote','half','w90')
EXTRA=tuple(w+'_'+v for w in WEIGHTS for v in ('pair','zpool','zpair'))
ARMS=old.ARMS+EXTRA
PRIMARY='5_dual_vote_zpool'
REFS=('5_dual_vote','nonweak','half_zpool','w90_zpool','5_dual_vote_zpair')
FIELDS=old.FIELDS+('changed_from_blend','wins_blend','losses_blend','global_sd_sum','local_sd_sum')

def policy(s,local,cells,order,emb,t):
    soft,heads,weights=old.policy(s,local,cells,order,emb,t)
    pool=f.pool_for(*order,200)
    pair=np.unique(heads[:2])
    a,b=s[pool].astype(float),local[pool].astype(float)
    sa,sb=float(a.std()),float(b.std())
    x=(a-a.mean())/max(sa,1e-8)
    y=(b-b.mean())/max(sb,1e-8)
    pos=np.searchsorted(pool,pair)
    for name in WEIGHTS:
        j=old.ARMS.index(name)
        w=weights[j]
        raw=(1-w)*s[pair]+w*local[pair]
        pairhead=pair[raw.argmax()]
        check(heads[j] not in pair or pairhead==heads[j],'raw winner changed within pair')
        z=(1-w)*x+w*y
        heads.extend([pairhead,pool[z.argmax()],pair[z[pos].argmax()]])
        weights.extend([w]*3)
    return soft,heads,weights,sa,sb

def evaluate(scores,q,t,ids,global_q,global_g):
    pid,cam,g,gcam=ids
    emb=f.unit(global_g)
    check(len(set(pid))==len(pid) and q.shape[1]==8 and np.allclose(f.unit(global_q)@emb.T,scores['equal'],rtol=0,atol=5e-6),'alignment')
    sums={m:np.zeros((len(ARMS),len(FIELDS))) for m in MODES}
    raw=[]
    for i,y in enumerate(pid):
        valid=(g>=0)&~((g==y)&(gcam==cam[i]))
        pos=valid&(g==y)
        cells=(t*q[i]).sum(2)
        local=cells.mean(1)
        def add(mode,ix):
            order=[ix[np.argsort(-scores[k][i,ix],kind='stable')] for k in ('backbone','fusion','equal')]
            soft,heads,weights,sa,sb=policy(scores['equal'][i],local,cells,order,emb,t)
            cache={u:f.metric(d.promote(u,soft),valid,pos) for u in set(heads)}
            base=cache[heads[0]][0]
            ref=cache[heads[3]][0]
            orig=heads[ARMS.index('5_dual_vote')]
            oldhit=cache[orig][0]
            for k,h in enumerate(heads):
                hit,ap,filtered=cache[h]
                sums[mode][k]+=[1,hit,ap,hit>base,hit<base,h!=heads[0],filtered,hit>ref,hit<ref,weights[k],h not in heads[:2],h!=orig,hit>oldhit,hit<oldhit,sa,sb]
            if mode=='raw':
                raw.append([cache[heads[k]][:2] for k in [ARMS.index(k) for k in (PRIMARY,*REFS)]])
        add('raw',np.arange(len(g)))
        positives=np.flatnonzero(pos)
        if len(positives)<3:continue
        rng=np.random.default_rng(1220+int(y))
        for c,ix in d.controls(g,valid,pos,y):
            if c!='n120_id60':continue
            first=ix[pos[ix]].item()
            extra=rng.permutation(positives[positives!=first])
            add(c+'/p1',ix)
            add(c+'/p3',np.sort(np.r_[ix,extra[:2]]))
    return {k:v.tolist() for k,v in sums.items()},np.asarray(raw)[np.argsort(pid)],np.sort(pid)

def aggregate(parts):
    first=next(iter(parts.values()))[2]
    check(all(np.array_equal(first,z[2]) for z in parts.values()),'identity mismatch')
    x=np.mean([z[1] for z in parts.values()],axis=0)
    idx=np.random.default_rng(1220).integers(len(x),size=(5000,len(x)))
    ci={}
    for j,name in enumerate(REFS,1):
        diff=100*(x[:,0]-x[:,j])
        ci[name]=np.vstack([diff.mean(0),np.quantile(diff[idx].mean(1),[.025,.975],axis=0)]).T.tolist()
    return dict(means={p:v[0] for p,v in parts.items()},paired=ci)

def validate(z,ref):
    check(all(z[k]==ref[k] for k in ('seed','step','dataset')) and set(z['means'])==set(ref['means']),'protocol')
    for ph,rows in z['means'].items():
        check(set(rows)==set(MODES),'gallery')
        for m,vals in rows.items():
            v=np.asarray(vals)
            check(v.shape==(len(ARMS),len(FIELDS)) and np.isfinite(v).all() and v.min()>=0,'range')
            n,h,ap,w,l,s,fil,win,loss,weight,third,changed,wb,lb,sa,sb=v.T
            check((n==n[0]).all() and (v<=n[:,None]+1e-6).all() and (w+l<=s).all() and (h-h[0]==w-l).all() and (h-h[3]==win-loss).all(),'balance')
            np.testing.assert_allclose(v[:len(old.ARMS),:11],ref['means'][ph][m],rtol=0,atol=1e-6)
            j=ARMS.index('5_dual_vote')
            check((h-h[j]==wb-lb).all() and (wb+lb<=changed).all(),'paired changes')
            check(changed[ARMS.index('5_dual_vote_pair')]==third[j],'third-head attribution')
            check(all(third[i]==0 for i,k in enumerate(ARMS) if k.endswith('pair')),'pair constraint')
    check(set(z['paired'])==set(REFS),'references')
    for name,ci in z['paired'].items():
        v=np.array(ci)
        check(v.shape==(2,3) and np.isfinite(v).all() and (v[:,1]<=v[:,2]).all(),'interval')
        rows=[np.array(r['raw']) for r in z['means'].values()]
        diff=[100*(r[ARMS.index(PRIMARY),1:3]-r[ARMS.index(name),1:3])/r[0,0] for r in rows]
        np.testing.assert_allclose(v[:,0],np.mean(diff,0),atol=1e-6)

def report(data,root):
    by={}
    with (root/'scores.csv').open('w',encoding='utf-8-sig',newline='') as file:
        wr=csv.writer(file);wr.writerow(['dataset','seed','step','phase','gallery','arm',*FIELDS])
        for z in data:
            for ph,rows in z['means'].items():
                for m,values in rows.items():
                    for arm,v in zip(ARMS,values):
                        wr.writerow([z['dataset'],z['seed'],z['step'],ph,m,arm,*v])
                        by.setdefault((z['dataset'],m,arm),[]).append(100*(np.array(v[1:3])-values[ARMS.index('5_dual_vote')][1:3])/v[0])
    with (root/'paired.csv').open('w',encoding='utf-8-sig',newline='') as file:
        wr=csv.writer(file);wr.writerow('dataset seed step reference metric delta_pp lo hi'.split())
        for z in data:
            for name,v in z['paired'].items():
                for k,r in zip(('rank1','map'),v):wr.writerow([z['dataset'],z['seed'],z['step'],name,k,*r])
    lines=['# Scale and candidate ablation',f'Completed {len(data)}/20. Changes vs 5_dual_vote, pp. Primary arm: '+PRIMARY,'',
           '|Dataset|Gallery|Method|Rank-1|mAP|','|---|---|---|---:|---:|']
    for key,vs in by.items():
        if len(vs)==(40 if key[0]=='market' else 60):
            a,b=np.mean(vs,0)
            lines.append('|'+'|'.join(key)+f'|{a:+.3f}|{b:+.3f}|')
    (root/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

