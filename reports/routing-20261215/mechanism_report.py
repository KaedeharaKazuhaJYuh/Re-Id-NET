import json,sys,csv
from pathlib import Path
from math import isclose
from transfer_grid import PH,DEPTH

def verify(z,ref):
    if (z['n'],z['gallery'],z['seed'],z['step'])!=(120,1859,29,120):raise ValueError('protocol')
    rows=[]
    for ph in (*PH,'pooled'):
        r=z['results'][ph]
        for key in ['base']+[f'{k}/{a}/one' for k in DEPTH for a in ('fixed','union')]:
            target=ref[ph][key.replace('/one','/pure')]['mean']
            if any(not isclose(r[key]['mean'][i],target[j],abs_tol=1e-6) for i,j in enumerate([0,1,2,4])):
                raise ValueError(('parity',ph,key))
        for depth in DEPTH:
            if ph=='pooled':continue
            counts=z['counts'][ph][str(depth)]
            f,u=[r[f'{depth}/{a}/one']['mean'] for a in ('fixed','union')]
            for i,w,l in [(0,'win/','loss/'),(2,'added','removed')]:
                if round((f[i]-u[i])*120)!=sum(v*(int(k.startswith(w))-int(k.startswith(l))) for k,v in counts.items()):
                    raise ValueError('event balance')
        for key,row in r.items():
            for comp,ci in row.items():
                if comp=='mean':continue
                rows.append([ph,key,comp,*row['mean'],*ci[0],*ci[1]])
    if len(rows)!=220:raise ValueError('incomplete')
    return rows

if __name__=='__main__':
    read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
    path=Path(sys.argv[1])
    z=read(path)
    rows=verify(z,read('market-transfer-20261215-131336-176.json')['results'])
    with path.with_suffix('.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow('phase method reference rank1 mAP coverage filtered rank_pp rank_lo rank_hi map_pp map_lo map_hi'.split())
        w.writerows(rows)
    print(z['counts']['rect']['5'])
