"""Label-free ranking on natural and paired diagnostic galleries."""
import json,sys,csv,zipfile,tempfile,hashlib
from pathlib import Path
import numpy as np
import density_eval as d
from density_eval import f
ARMS=('global','local','spatial','nonweak','support','combined')
MODES=('p1','p2','p3','near','far','same_camera','other_camera')
FIELDS=('n','hits','ap_sum','wins','losses','switches','filtered')
def select(scores,local,cells,order,emb):
    a,b,e=order
    soft,heads,group,info,_=d.rank(scores,local,cells,a,b,e)
    g,j=heads[:2]
    spatial=j if info[2]>=6 else g
    candidate=spatial if group!='weak' else g
    supported=False
    if g!=j:
        # Compare both winners to the same five remaining soft neighbours.
        others=soft[(soft!=g)&(soft!=j)][:5]
        if len(others)==5:
            supported=float(emb[others].mean(0)@(emb[j]-emb[g]))>0
    return soft,(g,j,spatial,candidate,j if supported else g,candidate if supported else g)

def evaluate(scores,q,t,ids,global_q,global_g):
    pid,cam,g,gcam=ids
    emb=f.unit(global_g)
    if len(set(pid))!=len(pid) or q.shape[1]!=8 or not np.allclose(f.unit(global_q)@emb.T,scores['equal'],rtol=0,atol=5e-6):
        raise ValueError('alignment')
    out={'raw':np.zeros((len(ARMS),len(FIELDS)))}
    for c in d.CONDITIONS[3:]:
        for m in MODES:out[c+'/'+m]=np.zeros_like(out['raw'])
    for i,y in enumerate(pid):
        valid=(g>=0)&~((g==y)&(gcam==cam[i]))
        pos=valid&(g==y)
        positives=np.flatnonzero(pos)
        cells=(t*q[i]).sum(2)
        local=cells.mean(1)
        s=scores['equal'][i]
        def add(name,ix):
            order=[ix[np.argsort(-scores[k][i,ix],kind='stable')] for k in ('backbone','fusion','equal')]
            soft,heads=select(s,local,cells,order,emb)
            cache={u:f.metric(d.promote(u,soft),valid,pos) for u in set(heads)}
            ref=cache[heads[0]][0]
            for k,h in enumerate(heads):
                hit,ap,filtered=cache[h]
                out[name][k]+=[1,hit,ap,hit>ref,hit<ref,h!=heads[0],filtered]
        add('raw',np.arange(len(g)))
        if len(positives)<3:continue
        rng=np.random.default_rng(1220+int(y))
        crng=np.random.default_rng(1221+int(y))
        for cell,ix in d.controls(g,valid,pos,y):
            first=ix[pos[ix]].item()
            if cell==d.CONDITIONS[3]:
                extra=rng.permutation(positives[positives!=first])
                affinity=emb[extra]@emb[first]
                variants={'p1':extra[:0],'p2':extra[:1],'p3':extra[:2],
                          'near':extra[[affinity.argmax()]],'far':extra[[affinity.argmin()]]}
                same=extra[gcam[extra]==gcam[first]]
                other=extra[gcam[extra]!=gcam[first]]
                if len(same) and len(other):
                    variants.update(same_camera=crng.choice(same,1),other_camera=crng.choice(other,1))
            for mode,extra_ix in variants.items():
                add(cell+'/'+mode,np.sort(np.concatenate([ix,extra_ix])))
    return {k:v.tolist() for k,v in out.items()}

def check(ok,msg):
    if not ok:raise ValueError(msg)
def validate(z,ref,prior):
    check(all(z[k]==ref[k]==prior[k] for k in ('step','seed','dataset')),'metadata')
    check(set(z['means'])==set(ref['means'])==set(prior['means']),'phases')
    for ph,rows in z['means'].items():
        check(set(rows)=={'raw'}|{c+'/'+m for c in d.CONDITIONS[3:] for m in MODES},'design')
        for key,row in rows.items():
            arr=np.asarray(row)
            check(arr.shape==(6,7) and np.isfinite(arr).all() and arr.min()>=0,'values')
            n,h,ap,w,l,s,fil=arr.T
            check((n==n[0]).all() and (arr<=n[:,None]+1e-6).all() and (h-h[0]==w-l).all() and (w+l<=s).all(),'balance')
            if key=='raw':
                for j,arm in enumerate(('global_soft','local_soft','spatial')):
                    v=np.array(prior['means'][ph]['stats'])[0,:,d.ARMS.index(arm)].sum(0)
                    np.testing.assert_allclose(arr[j],v[[0,4,5,2,3,1,6]],rtol=0,atol=1e-6)
                continue
            c,m=key.split('/')
            check(not fil.any(),'invalid sample')
            if m.startswith('p'):
                v=np.array(ref['means'][ph])[d.CONDITIONS.index(c)-3,int(m[1])].sum(0)
                np.testing.assert_allclose(arr[:4,:6],v[:,:6],rtol=0,atol=1e-6)
            if m in ('near','far'):check(n[0]==rows[c+'/p2'][0][0],'unmatched')
            if m in ('same_camera','other_camera'):
                check(n[0]==rows[c+'/same_camera'][0][0],'camera mismatch')
                if z['dataset']=='prcc':check(n[0]==0,'camera proxy')

def report(data,root):
    by={}
    with (root/'scores.csv').open('w',encoding='utf-8-sig',newline='') as file:
        wr=csv.writer(file)
        wr.writerow(['dataset','seed','step','phase','gallery','arm',*FIELDS])
        for z in data:
            for ph,rows in z['means'].items():
                for name,row in rows.items():
                    for arm,v in zip(ARMS,row):
                        wr.writerow([z['dataset'],z['seed'],z['step'],ph,name,arm,*v])
                        if v[0]:
                            by.setdefault((z['dataset'],name,arm),[]).append(100*(np.array(v[1:3])-row[0][1:3])/v[0])
    lines=['# Neighbour support',f'Completed {len(data)}/20. Changes in pp vs global. Empty camera comparisons omitted.','',
           '|Dataset|Gallery|Policy|Rank-1|mAP|','|---|---|---|---:|---:|']
    for key,vs in by.items():
        if len(vs)==(40 if key[0]=='market' else 60):
            a,b=np.mean(vs,0)
            lines.append('|'+'|'.join(key)+f'|{a:+.3f}|{b:+.3f}|')
    (root/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

