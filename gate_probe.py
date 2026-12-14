"""Post-hoc diagnostic, no identity labels in score construction."""
import numpy as np
from blind_match import paired,metrics

def routing(grid,soft,weights):
    if grid.shape!=soft.shape or len(grid)!=len(weights) or not np.isfinite(weights).all() or weights.min()<0 or weights.max()>1:raise ValueError("inputs")
    # 4 Var(w) is in [0,1] for any visibility field on [0,1].
    gate=np.clip(4*weights.var(axis=1),0.,1.)
    routed=grid+gate[:,None]*(soft-grid)
    keep=routed.copy()
    keep[np.arange(len(grid)),grid.argmax(1)]=np.nextafter(routed.max(1),np.inf,dtype=routed.dtype)
    return dict(grid=grid,ensemble=soft,half=(grid+soft)*.5,gated=routed,protect=keep),gate

def diagnose(grid,soft,weights,ids,known=None):
    arms,g= routing(grid,soft,weights)
    if known is not None:arms['known']=known
    ids=tuple(map(np.asarray,ids))
    out=paired(arms,ids)
    correct={k:metrics(v,ids)[:,0].astype(bool) for k,v in arms.items()}
    lost=correct['grid']&~correct['ensemble']
    gained=~correct['grid']&correct['ensemble']
    qi,qc,gi,gc=map(np.asarray,ids)
    stats=[]
    for j in np.flatnonzero(lost):
        valid=~((gi==qi[j])&(gc==qc[j]))&(gi>=0)
        orig=np.argmax(np.where(valid,grid[j],-np.inf))
        nxt=np.argmax(np.where(valid,soft[j],-np.inf))
        o=np.argsort(-soft[j],kind='stable');o=o[valid[o]]
        stats.append([float(grid[j,orig]-grid[j,nxt]),float(soft[j,nxt]-soft[j,orig]),int(np.flatnonzero(gi[o]==qi[j])[0]+1),float(g[j])])
    for k,v in out.items():
        v.update(repaired=int((lost&correct[k]).sum()),retained_gains=int((gained&correct[k]).sum()),
                 new_losses=int((correct['grid']&correct['ensemble']&~correct[k]).sum()))
    out['diagnostics']=dict(mean_gate=float(g.mean()),losses=len(stats),
        median_grid_margin_soft_margin_first_positive_rank_gate=np.median(stats,axis=0).tolist() if stats else None,
        known_repaired=int((lost&correct['known']).sum()) if known is not None else None)
    return out

