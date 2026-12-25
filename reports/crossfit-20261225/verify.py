import csv
from pathlib import Path
def read(name):
    with Path(__file__).with_name(name+'.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
for name in ['effects','rules']:
    for r in read(name):
        n=17040 if r['fold']=='transfer' else 7200
        assert abs(100*(int(r['wins'])-int(r['losses']))/n-float(r['r1_pp']))<1e-8
        assert abs(float(r['r1_pp'])-float(r['random_r1_pp'])-float(r['vs_random_r1_pp']))<1e-8
for method,count in [('ridge',0),('pooled',1)]:
    rows=[r for r in read('repeats') if r['method']==method]
    assert len(rows)==20 and sum(float(r['r1_pp'])>0 for r in rows)==count
print('Verified aggregate deltas and repeated split counts')
