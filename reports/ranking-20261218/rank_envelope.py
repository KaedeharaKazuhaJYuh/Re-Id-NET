"""Real-valued convex envelope using exact rational comparisons at breakpoints."""
from fractions import Fraction as F
from collections import Counter
import numpy as np

def reachable(a,b,pos):
    i,j=a.argmax(),b.argmax()
    if pos[i] or pos[j]:return True
    if i==j:return False
    neg=np.flatnonzero(~pos)
    for p in np.flatnonzero(pos):
        strict=neg<p
        win0=(a[p]>a[neg])|((a[p]==a[neg])&~strict)
        win1=(b[p]>b[neg])|((b[p]==b[neg])&~strict)
        if not np.all(win0|win1):continue
        lo,hi,left,right=F(0),F(1),True,True
        for k in neg[win0!=win1]:
            x=F(float(a[p]))-F(float(a[k]))
            y=F(float(b[p]))-F(float(b[k]))
            cut=x/(x-y)
            if y>x:
                if cut>lo:lo,left=cut,p<k
                elif cut==lo:left=left and p<k
            else:
                if cut<hi:hi,right=cut,p<k
                elif cut==hi:right=right and p<k
            if lo>hi or (lo==hi and not (left and right)):break
        else:return True
    return False

def audit(a,b,ids):
    q,c,g,d=map(np.asarray,ids)
    if any(t.ndim!=1 or t.dtype.kind not in 'iuf' or not np.isfinite(t).all() or not (t==np.trunc(t)).all() for t in (q,c,g,d)):raise ValueError('invalid label')
    if a.shape!=b.shape or a.shape!=(len(q),len(g)) or not len(g) or not len(q) or len(q)!=len(c) or len(g)!=len(d) or not np.isfinite(a).all() or not np.isfinite(b).all() or (q<0).any():raise ValueError('input')
    z=Counter(dict.fromkeys('queries raw_change valid_change same_identity both_wrong gains losses grid_hits soft_hits interior_only'.split(),0))
    for x,y,pid,cam in zip(a,b,q,c):
        z['queries']+=1
        z['raw_change']+=int(x.argmax()!=y.argmax())
        valid=(g>=0)&~((g==pid)&(d==cam))
        x,y,h=x[valid],y[valid],g[valid]
        pos=h==pid
        if not pos.any():raise ValueError('missing cross-camera positive')
        i,j=x.argmax(),y.argmax()
        z['grid_hits']+=int(pos[i]);z['soft_hits']+=int(pos[j])
        if i==j:continue
        z['valid_change']+=1
        z['same_identity' if h[i]==h[j] else 'gains' if pos[j] else 'losses' if pos[i] else 'both_wrong']+=1
        if not pos[i] and not pos[j] and reachable(x,y,pos):z['interior_only']+=1
    z['oracle_extra']=z['gains']+z['interior_only']
    z['unreachable']=z['queries']-z['grid_hits']-z['oracle_extra']
    assert z['valid_change']==sum(z[k] for k in ('same_identity','both_wrong','gains','losses'))
    assert z['soft_hits']-z['grid_hits']==z['gains']-z['losses']
    return dict(z)
