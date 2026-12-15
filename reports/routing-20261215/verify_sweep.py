import csv,json,sys
from pathlib import Path
def verify(path):
    z=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    ref=json.loads(Path('depth-reference.json').read_text(encoding='utf-8-sig'))
    for k in ('manifest_sha256','paired_identities','step','seed','gallery_A','gallery_B','market_final_opened','fit_performed','market_official_test_used'):
        if z[k]!=ref[k]:raise ValueError(k)
    r=z['results']
    if not r['baseline_exact'] or r['matched']['gallery']!=3042 or r['matched']['draws']!=100:raise ValueError('protocol')
    rows=[]
    for ph,e,d in [('clean',0,0),('rect',47,39),('vertical',17,3)]:
        for i,k in enumerate((5,10,20,50,100)):
            pair=[]
            for key in ('A\u2192B','B\u2192A'):
                v=r['sweep'][key][ph][i]
                if v['k']!=k or v['D']+v['W']!=v['E'] or v['pool_hits']-v['equal_hits']!=v['union_only']-v['equal_only'] or not k<=v['mean_size']<=2*k+1:raise ValueError('counts')
                rows.append(dict(direction=key,phase=ph,**v))
                pair.append(v)
            if sum(v['E'] for v in pair)!=e or sum(v['D']+v['recovered_from_D5'] for v in pair)!=d:raise ValueError('D5')
            print(ph,k,'lost',sum(v['D'] for v in pair))
    with Path(path).with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(r['matched'])
if __name__=='__main__':verify(sys.argv[1])
