import sys,csv,json,math
from pathlib import Path
from transfer_grid import PH,DEPTH
def check(data,ref,n=120):
    names={'base','quarter_full','local_full','local_promote'}|{f'{k}/{a}/{m}' for k in DEPTH for a in ('equal','union','fixed','mutual') for m in ('pure','quarter')}
    rows=[]
    for ph in (*PH,'pooled'):
        d=data[ph]
        if set(d)!=names:raise ValueError('arms')
        if ph!='pooled':
            for key,label in [('base','global_only'),('quarter_full','grid')]:
                expected=ref[ph][label]['mean']
                got=d[key]['mean']
                if any(abs(got[i]-expected[j])>1e-6 for j,i in enumerate([0,1,5])):raise ValueError(('parity',ph,key,expected,got))
        for k,row in d.items():
            rank,m,coverage,size,invalid,raw=row['mean']
            if not all(0<=v<=1 for v in (rank,m,coverage,invalid,raw)):raise ValueError('range')
            if ph=='pooled':
                if any(abs(sum(data[p][k]['mean'][j] for p in PH)/4-v)>1e-8 for j,v in enumerate(row['mean'])):raise ValueError('pooling')
            elif round((rank-d['base']['mean'][0])*n)!=row['wins']-row['losses']:raise ValueError('paired')
            if '/' in k and abs(size-d[k.split('/')[0]+'/union/pure']['mean'][3])>1e-8:raise ValueError('budget')
            rows.append(dict(phase=ph,method=k,rank1=rank,mAP=m,coverage=coverage,size=size,invalid_first=invalid,raw50=raw,wins=row.get('wins'),losses=row.get('losses')))
    return rows
if __name__=='__main__':
    read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
    z=read(sys.argv[1])
    if (z['role'],z['seed'],z['step'],z['n'],z['gallery'])!=('calibration',29,120,120,1859):raise ValueError('protocol')
    rows=check(z['results'],read('blind-market.json')['results'])
    with Path(sys.argv[1]).with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Rectangular primary comparison',z['results']['rect']['5/fixed/pure'])
