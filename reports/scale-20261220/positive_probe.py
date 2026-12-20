"""Positive multiplicity, paired gallery intervention. Run in the Density project root."""
from pathlib import Path
import sys,csv,json,zipfile,hashlib,tempfile
import numpy as np
import density_eval as d
from density_eval import f
BINS=d.BINS
CELLS=d.CONDITIONS[3:]
COUNTS=('anchor','1','2','3')
ARMS=('global','local','spatial','spatial_nonweak')
def evaluate(scores,q,t,ids,global_q,global_g):
    pid,cam,g,gcam=ids
    if len(set(pid))!=len(pid) or q.shape[1]!=8 or not np.allclose(f.unit(global_q)@f.unit(global_g).T,scores['equal'],rtol=0,atol=5e-6):
        raise ValueError('alignment')
    z=np.zeros((4,4,4,4,7))
    for i,y in enumerate(pid):
        valid=(g>=0)&~((g==y)&(gcam==cam[i]))
        pos=valid&(g==y)
        positives=np.flatnonzero(pos)
        cells=(t*q[i]).sum(2)
        local=cells.mean(1)
        s=scores['equal'][i]
        rng=np.random.default_rng(1220+int(y))
        for name,ix in d.controls(g,valid,pos,y):
            first=ix[pos[ix]]
            if len(first)!=1:raise ValueError('positive anchor')
            if name==CELLS[0]:
                extra=rng.permutation(positives[positives!=first[0]])
            for ci,add in enumerate(([],[],extra[:1],extra[:2])):
                if ci and len(positives)<3:continue
                idx=np.sort(np.concatenate([ix,np.asarray(add,dtype=int)]))
                if len(idx)>200:raise ValueError('pool cap exceeded. Do not mix candidate budgets.')
                a,b,e=[idx[np.argsort(-scores[k][i,idx],kind='stable')] for k in ('backbone','fusion','equal')]
                soft,heads,group,info,_=d.rank(s,local,cells,a,b,e)
                h,j=heads[:2]
                spatial=j if info[2]>=6 else h
                choices=(h,j,spatial,spatial if group!='weak' else h)
                values={u:f.metric(d.promote(u,soft),valid,pos) for u in set(choices)}
                base=values[h][0]
                for k,u in enumerate(choices):
                    hit,ap,_=values[u]
                    z[CELLS.index(name),ci,BINS.index(group),k]+=[1,hit,ap,hit>base,hit<base,u!=h,len(idx)-len(ix)+1]
    return z.tolist()

def check(ok,msg):
    if not ok:raise ValueError(msg)
def validate(z,ref):
    check(all(z[k]==ref[k] for k in ('seed','dataset','step')) and set(z['means'])==set(ref['means']),'metadata')
    for p,values in z['means'].items():
        x=np.array(values)
        check(x.shape==(4,4,4,4,7) and np.isfinite(x).all() and x.min()>=0,p)
        n,hits,ap,w,l,s,m=np.moveaxis(x,-1,0)
        check((n==n[:,:,:,:1]).all() and (w-l==hits-hits[:,:,:,:1]).all() and (w+l<=s).all() and (s<=n).all() and (ap<=n+1e-6).all() and (hits<=n).all(),'events')
        check((m==n*np.array([1,1,2,3])[None,:,None,None]).all(),'positive count')
        ns=n[:,:,:,0].sum(2)
        check((ns[:,1:]==ns[0,1]).all() and 0<ns[0,1]<=ns[0,0],'matched support')
        for i,c in enumerate(CELLS):
            for j,k in enumerate(('global_soft','local_soft','spatial')):
                old=np.array(ref['means'][p]['stats'])[d.CONDITIONS.index(c),:,d.ARMS.index(k)]
                np.testing.assert_allclose(x[i,0,:,j,:6],old[:,[0,4,5,2,3,1]],rtol=0,atol=1e-6)
def report(data,root):
    from collections import defaultdict
    groups=defaultdict(list)
    with (root/'positive.csv').open('w',encoding='utf-8-sig',newline='') as file:
        wr=csv.writer(file)
        wr.writerow('dataset seed step phase negatives positives bin arm n hits ap_sum wins losses switched'.split())
        for z in data:
            for p,values in z['means'].items():
                for ci,cell in enumerate(np.array(values)):
                    for pi,condition in enumerate(cell):
                        for ai,arm in enumerate(ARMS):
                            for bi,group in enumerate(BINS):
                                wr.writerow([z['dataset'],z['seed'],z['step'],p,CELLS[ci],COUNTS[pi],group,arm,*condition[bi,ai,:6]])
                            total=condition.sum(0)
                            groups[z['dataset'],CELLS[ci],COUNTS[pi],arm].append(100*(total[ai,1:3]-total[0,1:3])/total[0,0])
    lines=['# Positive multiplicity audit',f'Completed {len(data)}/20. Equal phase and run weights. Changes vs global, pp. Anchor includes unmatched queries. Compare 1/2/3 only.','',
           '|dataset|negatives|positives|arm|Rank-1|mAP|','|---|---|---|---|---:|---:|']
    for k,g in groups.items():
        if len(g)==(40 if k[0]=='market' else 60):
            a,b=np.mean(g,axis=0)
            lines.append('|'+'|'.join(k)+f'|{a:+.3f}|{b:+.3f}|')
    (root/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

