"""Frozen exploratory full-scan ablation. Select without labels; return aggregates only."""
import numpy as np

def norm(x):
    x=np.asarray(x,dtype=np.float32)
    if not np.isfinite(x).all(): raise ValueError('nonfinite features')
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)

def graph(features):
    x=norm(features)
    if len(x)<200:raise ValueError('pool below 200')
    s=x@x.T
    np.fill_diagonal(s,-np.inf)
    # Stable cutoff even if multiple candidates have exactly equal similarity.
    top=np.argsort(-s,axis=1,kind='stable')[:,:10].copy()
    edges=[set(row) for row in top]
    mutual=[{j for j in row if i in edges[j]} for i,row in enumerate(edges)]
    return edges,mutual

def suppress(order,edges,adaptive):
    head=list(order[:10]);skip=[]; why={}
    blocked={}
    def add(i):
        for j in edges[i]:blocked.setdefault(j,i)
    for i in head:add(i)
    for i in order[10:200]:
        if i in blocked:
            skip.append(i);why[i]=blocked[i];continue
        head.append(i);add(i)
        if len(head)==50:break
    if len(head)<50:head.extend(skip[:50-len(head)])
    chosen=set(head)
    result=np.array(head+[i for i in order[:200] if i not in chosen]+list(order[200:]))
    return result,why

def scores(base,q,g,vis):
    q,g=norm(q),norm(g)
    if q.shape[1:]!=g.shape[1:] or vis.shape!=q.shape[:2] or np.any((vis<0)|(vis>1)) or not np.isfinite(vis).all() or np.any(vis.sum(1)==0):raise ValueError('geometry')
    local=np.stack([q[:,j]@g[:,j].T for j in range(q.shape[1])],axis=1)
    def mix(w):
        return .75*base+.25*(local*w[:,:,None]).sum(1)/w.sum(1,keepdims=True)
    return dict(global_only=base,grid=mix(np.ones_like(vis)),visible=mix(vis),shift=mix(np.roll(vis,vis.shape[1]//2,axis=1)))

def evaluate(arms,graphs,ids,focus=None):
    qi,qc,gi,gc=map(np.asarray,ids)
    if len(set(qi))!=len(qi):raise ValueError('one query per identity required')
    boot=np.random.default_rng(20261213).integers(len(qi),size=(10000,len(qi)))
    results={};ref=None
    for key,s in arms.items():
        if not np.isfinite(s).all() or s.shape!=(len(qi),len(gi)):raise ValueError('scores')
        orders=np.argsort(-s,axis=1,kind='stable')
        for mode,edges in zip(('none','fixed','mutual'),(None,*graphs)):
            rows=[];cause=np.zeros(4,int);lostq=0
            for j,o in enumerate(orders):
                r,why=(o,{}) if edges is None else suppress(o,edges,mode=='mutual')
                # Labels are consulted only after the full permutation is fixed.
                same=gi==qi[j];valid=~(same&(gc==qc[j]));pos=same&valid
                ranks=np.flatnonzero(pos[r[valid[r]]])+1
                if not len(ranks):raise ValueError('missing gallery positive')
                z=r[:50];hit=pos[z].any()
                rows.append([int(hit),len(set(gi[z[valid[z]]])),int(pos[z].sum()),int(ranks[0]==1),float((np.arange(1,len(ranks)+1)/ranks).mean())])
                lostq+=int(pos[o[:50]].any() and not hit)
                for i in o[:50][pos[o[:50]]]:
                    if i in z:continue
                    h=why[i]
                    cause[0 if pos[h] else 1 if same[h] else 2]+=1
                    cause[3]+=int(not hit)
            a=np.asarray(rows)
            if ref is None:ref=a
            if mode=='none':parent=a
            cmp=a-ref
            ci=np.quantile(cmp[boot].mean(axis=1),[.025,.975],axis=0)
            result=dict(mean=a.mean(0).tolist(),delta=cmp.mean(0).tolist(),ci=ci.tolist(),
                gains=int((cmp[:,0]>0).sum()),losses=int((cmp[:,0]<0).sum()),
                suppression_lost_queries=lostq,suppression_gained_queries=int((a[:,0]>parent[:,0]).sum()),
                dropped_positive_by_blocker=cause[:3].tolist(),dropped_on_lost_queries=int(cause[3]))
            if focus is not None:result['common_miss_hits']=int(a[focus,0].sum())
            results[key+'_'+mode]=result
    return results
