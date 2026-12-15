"""Post hoc controls on the calibration aggregates only."""
import csv,json
from itertools import combinations
from pathlib import Path
from route_report import verify
from mechanism_report import verify as mechanism
from transfer_report import check
from scan_report import check as scan

def envelope(points,budget):
    # Extreme points: feasible single policies, or a mixture saturating the budget.
    choices=[(y,str(k)) for k,(x,y) in points.items() if x<=budget]
    for (a,(x,y)),(b,(u,v)) in combinations(sorted(points.items()),2):
        if x<budget<u:
            t=(budget-x)/(u-x)
            choices.append((y+t*(v-y),f'{a}/{b}@{t:.6f}'))
    return max(choices)

def holm(p):
    out={};prev=0
    for i,k in enumerate(sorted(p,key=p.get)):
        prev=max(prev,min(1,p[k]*(len(p)-i)))
        out[k]=prev
    return out

def run(folder):
    def read(name):
        return json.loads((folder/name).read_text(encoding='utf-8-sig'))['results']
    transfer=read('market-transfer-20261215-131336-176.json')
    mech=read('market-mechanism-20261215-132006-848.json')
    route=read('market-route-20261215-134314-796.json')
    for name,fn,prior in [('market-mechanism-20261215-132006-848.json',mechanism,transfer),
                          ('market-route-20261215-134314-796.json',verify,mech)]:
        fn(json.loads((folder/name).read_text(encoding='utf-8-sig')),prior)
    if len(check(transfer,read('blind-market.json')))!=180:raise ValueError('transfer')
    prcc=scan(read('verifier-20261215-130351-515.json')['scan'],read('promotion-20261215-125701-156.json')['promotion'])
    if len(prcc)!=864:raise ValueError('scan')
    adjusted=holm({(key,i):r['pooled']['upper_tail'][i] for key,r in route.items() for i in range(2)})
    rows=[]
    for key,data in route.items():
        for ph,r in data.items():
            d=transfer[ph]
            for i,label in enumerate(['rank1','mAP']):
                points={0:(0,d['base']['mean'][i])}
                for k in [5,20,50]:
                    m=d[f'{k}/union/pure']['mean']
                    points[k]=(m[3],m[i])
                cost=r['mean'][2]
                best,mix=envelope(points,cost)
                obs=r['mean'][i]
                rows.append([key,ph,label,cost,obs*100,r['random_mean'][i]*100,r['upper_tail'][i],
                             adjusted.get((key,i),'') if ph=='pooled' else '',mix,best*100,(obs-best)*100])
    return rows

if __name__=='__main__':
    folder=Path(__file__).resolve().parent
    rows=run(folder)
    with (folder/'budget-audit.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow('policy condition metric candidates score_pct shuffle_pct p_upper pooled_holm best_mix ceiling_pct difference_pp'.split())
        w.writerows(rows)
    for row in rows:
        if row[1]=='pooled':print(*row)
