"""Training-only controller: score features are calculated before label-based mining."""
import numpy as np
import torch

def features(a,b,w):
    """Query features from grid scores, soft scores and predicted spatial weights."""
    if a.shape!=b.shape or len(a)!=len(w) or not all(np.isfinite(z).all() for z in (a,b,w)):raise ValueError('scores')
    sd=a.std(1).clip(1e-6)
    def gap(s):
        top=np.partition(s,-2,axis=1)[:,-2:]
        return (top[:,1]-top[:,0])/sd
    return np.stack([w.mean(1),w.std(1),w.min(1),gap(a),gap(b),(a.argmax(1)==b.argmax(1)).astype(float),(b-a).std(1)/sd],1)

def mine(a,b,w,ids):
    """Training only. IDs are query identity/camera, gallery identity/camera arrays."""
    x=features(a,b,w);qi,qc,gi,gc=map(np.asarray,ids)
    m=[];d=[]
    for j,pid in enumerate(qi):
        pos=np.flatnonzero((gi==pid)&(gc!=qc[j]))
        neg=np.flatnonzero((gi!=pid)&(gi>=0))
        if not len(pos) or len(neg)<5:raise ValueError('insufficient candidates')
        i=pos[np.argmax(a[j,pos])]
        rivals=neg[np.argsort(-a[j,neg],kind='stable')[:5]]
        scale=max(1e-6,float(a[j].std()))
        base=(a[j,i]-a[j,rivals])/scale
        m.append(base);d.append((b[j,i]-b[j,rivals])/scale-base)
    return x,np.stack(m),np.stack(d)

def fit(blocks):
    x,m,d=[np.concatenate(z).astype('float64') for z in zip(*blocks)]
    mu=x.mean(0);std=x.std(0).clip(1e-5)
    xx=torch.from_numpy(((x-mu)/std).clip(-4,4))
    m=torch.from_numpy(m);d=torch.from_numpy(d)
    report=dict(query_views=len(x),pairs=m.numel(),near=int((abs(m)<=.1).sum()),crossings=int((m*(m+d)<0).sum()),mu=mu.tolist(),std=std.tolist())
    # Downweight easy pairs, emphasize close decisions without thresholding at inference.
    weights=1/(1+(m/.5).square())
    for arm,n in [('constant',0),('learned',x.shape[1])]:
        h=torch.cat([torch.ones_like(xx[:,:1]),xx[:,:n]],1)
        beta=torch.zeros(n+1,dtype=torch.float64,requires_grad=True)
        opt=torch.optim.LBFGS([beta],max_iter=80,line_search_fn='strong_wolfe')
        def loss():
            opt.zero_grad()
            t=(h@beta).sigmoid()[:,None]
            v=(torch.nn.functional.softplus(-(m+t*d)/.15)*weights).sum()/weights.sum()+.002*beta.square().sum()
            v.backward()
            return v
        opt.step(loss)
        report[arm]=beta.detach().tolist()
    return report

def evaluate(a,b,w,ids,model):
    from blind_match import paired,metrics
    x=features(a,b,w)
    z=((x-model['mu'])/model['std']).clip(-4,4)
    v=np.array(model['learned'])
    t=1/(1+np.exp(-(v[0]+z@v[1:])))
    c=float(1/(1+np.exp(-model['constant'][0])))
    arms=dict(grid=a,ensemble=b,half=(a+b)*.5,constant=a+c*(b-a),learned=a+t[:,None]*(b-a))
    report=paired(arms,ids)
    correct={k:metrics(r,ids)[:,0].astype(bool) for k,r in arms.items()}
    lost=correct['grid']&~correct['ensemble'];won=~correct['grid']&correct['ensemble']
    for k,r in report.items():
        r.update(repaired=int((lost&correct[k]).sum()),retained=int((won&correct[k]).sum()),new_loss=int((correct['grid']&correct['ensemble']&~correct[k]).sum()))
    diff=metrics(arms['learned'],ids)-metrics(arms['constant'],ids)
    idx=np.random.default_rng(20261213).integers(len(x),size=(10000,len(x)))
    report['learned'].update(gate=float(t.mean()),gate_sd=float(t.std()),vs_constant=diff.mean(0).tolist(),constant_ci=np.quantile(diff[idx].mean(1),[.025,.975],axis=0).tolist())
    return report
