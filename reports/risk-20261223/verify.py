from pathlib import Path
import csv
from statistics import mean

def rows(name):
    with Path(__file__).with_name(name+'.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

scores=rows('scores')
for fold,n,net in [('held',7200,-42),('transfer',17040,247)]:
    d={r['arm']:r for r in scores if r['study']=='rescue' and r['fold']==fold}
    assert len(d)==16 and all(float(r['n'])==n for r in d.values())
    for field in ('hits','wins','losses'):
        print(fold,field,float(d['rescue'][field])-float(d['stable'][field]))
    assert float(d['rescue']['hits'])-float(d['stable']['hits'])==net
    for arm in ('stable','rescue','global','zpool','local'):
        print(arm,*[round(100*float(d[arm][k])/n,3) for k in ('hits','ap_sum')])
    a=[r for r in rows('paired') if r['fold']==fold and r['reference']=='stable' and r['metric']=='rank1']
    assert len(a)==10 and all(float(r['delta_pp'])*net>0 for r in a)
    print('positive / negative intervals',sum(float(r['low'])>0 for r in a),sum(float(r['high'])<0 for r in a))
for ds in ('market','prcc'):
    a=[r for r in rows('performance') if r['study']=='rescue' and r['dataset']==ds]
    assert len(a)==10
    print(ds,mean(float(r['dense_ms']) for r in a)/mean(float(r['sparse_ms']) for r in a))

