"""Reconstruct separable agreement/disagreement policies from paired arm means."""
import csv,json
from pathlib import Path
from itertools import product
from math import isclose
from mechanism_report import verify

def grid(results):
    for ph,r in results.items():
        for arm in ('union','fixed'):
            def scores(k,m):
                return r['base' if k==0 else f'{k}/{arm}/{m}']['mean'][:2]
            base=scores(0,'one')
            for a,b in product((0,5,20,50),repeat=2):
                agree=[x-y for x,y in zip(scores(a,'one'),scores(a,'guard'))]
                disagree=[x-y for x,y in zip(scores(b,'guard'),base)]
                out=[x+y+z for x,y,z in zip(base,agree,disagree)]
                if (a,b)==(5,20):
                    if not all(isclose(x,y,abs_tol=1e-10) for x,y in zip(out,scores('adaptive','one'))):
                        raise ValueError('routing identity')
                yield [ph,arm,a,b,*(round(x*100,7) for x in out),round(agree[0]*120,6),round(disagree[0]*120,6)]

if __name__=='__main__':
    read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
    z=read('market-mechanism-20261215-132006-848.json')
    verify(z,read('market-transfer-20261215-131336-176.json')['results'])
    rows=list(grid(z['results']))
    with open('market-routing-grid.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow('phase arm agree_k disagree_k rank_pct map_pct agree_net_per120 disagree_net_per120'.split())
        w.writerows(rows)
    for r in rows:
        if r[1]=='union' and r[2:4] in ([5,20],[20,5],[0,20],[5,5],[20,20]):print(*r)
