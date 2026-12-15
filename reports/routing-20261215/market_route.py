"""Compare union routing against identical per-condition depth counts on shuffled queries."""
import numpy as np
import json
from market_mechanism import PH,norm,metrics

def collect(v,gt,ids):
    q,c,g,d=ids
    t=norm(v['tokens']['stage3'])
    rows=[]; flags=[]
    for i,pid in enumerate(q):
        a,b,e=[np.argsort(-v['scores'][key][i],kind='stable') for key in ('backbone','fusion','equal')]
        flags.append(a[0]==b[0])
        valid=(g>=0)&~((g==pid)&(c[i]==d))
        pos=valid&(g==pid)
        if not pos.any():raise ValueError('no match')
        row=[metrics(e,e,valid,pos)[:2]+[0]]
        for k in [5,20]:
            pool=np.unique(np.r_[a[:k],b[:k],e[0]])
            s=(gt[pool]*t[i][None,:,:]).sum(2).mean(1)
            w=pool[np.argmax(s)]
            order=np.r_[w,e[e!=w]]
            row.append(metrics(order,pool,valid,pos)[:2]+[len(pool)])
        rows.append(row)
    return np.array(rows),np.array(flags)

def compare(x,flag,reps=10000):
    # Same identity permutation in all four conditions retains cross-condition dependence.
    n=x.shape[1]
    rng=np.random.default_rng(20261215)
    perm=np.array([rng.permutation(n) for _ in range(reps)])
    idx=rng.integers(n,size=(reps,n))
    out={}
    for name,i in [('adaptive',1),('guard',0)]:
        high=x[:,:,2]
        diff=x[:,:,i]-high
        actual=high+flag[:,:,None]*diff
        shuffled=np.stack([h.mean(0)+f[perm].astype(float)@d/n for h,f,d in zip(high,flag,diff)])
        res={}
        for j,ph in enumerate((*PH,'pooled')):
            pick=lambda arr:arr[j] if ph!='pooled' else arr.mean(0)
            obs=pick(actual)
            rand=pick(shuffled)
            row=dict(mean=obs.mean(0).tolist(),random_mean=rand.mean(0).tolist(),
                     random_range=np.quantile(rand,[.025,.975],axis=0).tolist(),
                     upper_tail=((1+(rand[:,:2]>=obs.mean(0)[:2]-1e-12).sum(0))/(reps+1)).tolist())
            for label,ref in [('base',0),('k5',1),('k20',2)]:
                delta=(obs-pick(x[:,:,ref]))[:,:2]*100
                ci=np.quantile(delta[idx].mean(1),[.025,.975],axis=0)
                row[label]=np.vstack([delta.mean(0),ci]).T.tolist()
            if ph!='pooled':
                row['agree_n']=int(flag[j].sum())
                for label,mask in [('agree',flag[j]),('disagree',~flag[j])]:
                    change=obs[mask,0]-x[j,mask,0,0]
                    row[label]=[int((change>0).sum()),int((change<0).sum())]
            res[ph]=row
        out[name]=res
    return out

if __name__=='__main__':
    import torch,transfer_collect as dense
    torch.set_num_threads(1)
    q,g,state,p=dense.load_roles()
    names=('clean','heavy','heavy_vertical','texture')
    parts,tokens,features,ids=dense.replay_embeddings(q,g,state,p,conditions=names)
    gt=norm(tokens['stage3'])
    x,f=zip(*(collect(parts[ph],gt,ids) for ph in names))
    print(json.dumps(dict(n=len(q),gallery=len(g),seed=state['config']['seed'],step=state['progress']['steps'],
                          results=compare(np.stack(x),np.stack(f))),allow_nan=False))
