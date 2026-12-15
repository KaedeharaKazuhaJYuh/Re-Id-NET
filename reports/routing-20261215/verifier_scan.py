"""Frozen PRCC verifier attribution. All oracle tests are diagnostic only."""
import numpy as np
import json
from pathlib import Path
from collections import Counter
from promotion import choose,promote,norm,DEPTH,PH,nearest,ap
from rank_envelope import reachable
WEIGHTS=(.25,.5,.75,1.)
def local_scores(q,t,ix):
    out={}
    for name,c in [('stage2',slice(0,160)),('grid',slice(160,None))]:
        sim=(q[None,:,c]*t[ix,:,c]).sum(2)
        out[name]=sim.mean(1)
        if name=='grid':out['trim']=np.partition(sim,2,axis=1)[:,2:].mean(1)
    return out

def classify(base,local,pos):
    if not pos.any() or pos[base.argmax()]:raise ValueError('expected a covered error')
    if pos[local.argmax()]:return 'local_wins'
    if reachable(base,local,pos):return 'interior'
    h=base.argmax()
    ii=np.flatnonzero(pos)
    can_beat=(local[ii]>local[h])|((local[ii]==local[h])&(ii<h))
    return 'other_block' if can_beat.any() else 'incumbent_block'

def evaluate(d,edges,gt,qt):
    g=d['gallery_ids'];q=d['query_ids']
    def prepare(x):
        if x.shape[1:]!=(8,480):raise ValueError('stages')
        return np.concatenate((norm(x[:,:,:160]),norm(x[:,:,160:])),axis=-1)
    gt=prepare(gt)
    results={}
    for ph in PH:
        t=prepare(qt[ph]);s=d[ph]
        rows={}
        for i,pid in enumerate(q):
            a,b,e=[np.argsort(-s[key][i],kind='stable') for key in ('backbone','fusion','equal')]
            pos=g==pid;ref=int(pos[e[0]]);initial=ap(pos[e])
            for k in DEPTH:
                pools=choose(a,b,e,k,edges)
                route=5 if a[0]==b[0] else 20
                for arm,pool in pools.items():
                    ix=np.sort(pool);base=s['equal'][i,ix];valid=pos[ix]
                    new=bool(valid.any() and not pos[pools['union']].any())
                    scores=local_scores(t[i],gt,ix)
                    classes={name:classify(base,v,valid) for name,v in scores.items()} if new else {}
                    rescue=any(v in ('local_wins','interior') for v in classes.values())
                    for name,v in scores.items():
                        for w in WEIGHTS:
                            j=int(ix[np.argmax((1-w)*base+w*v)])
                            hit=int(pos[j])
                            delta=ap(pos[promote(e,j)])-initial if j!=e[0] else 0.
                            for tag in ([str(k),'adaptive'] if k==route else [str(k)]):
                                key='/'.join([tag,arm,name,str(w)])
                                row=rows.setdefault(key,Counter(dict.fromkeys('n coverage baseline hits wins losses extra converted local_wins interior incumbent_block other_block oracle_any ap_delta'.split(),0)))
                                row.update(dict(n=1,coverage=int(valid.any()),baseline=ref,hits=hit,wins=max(0,hit-ref),losses=max(0,ref-hit),extra=int(new),converted=int(new)*hit,ap_delta=delta,oracle_any=int(rescue)))
                                if new:row[classes[name]]+=1
        results[ph]=rows
    return results

def report(data):
    result={}
    for ph in PH:
        result[ph]={}
        for d in data.values():
            for key,row in d[ph].items():
                result[ph].setdefault(key,Counter()).update(row)
    return result
if __name__=='__main__':
    import torch,run_frozen_prcc_ab_packed as runner
    old=runner.base.ReID
    feats=[];tokens=[]
    def spatial(m,inp,out):
        tokens.append((torch.cat([torch.nn.functional.adaptive_avg_pool2d(x.float(),(4,2)) for x in out[1:3]],1)).flatten(2).transpose(1,2).detach().cpu())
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
        return dict(baseline_exact=True,scan=report(result))
    runner.base.ReID=capture
    runner.metric.evaluate_prcc_ab=diagnostic
    runner.main()

