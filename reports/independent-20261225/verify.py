import csv
from pathlib import Path
def read(name):
    with Path(__file__).with_name(name+'.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
for pair in ['primary','secondary']:
    arms={r['arm']:r for r in read('scores') if r['pair']==pair}
    assert len(arms)==8
    for r in arms.values():
        assert abs(float(r['rank1'])-float(arms['stable']['rank1'])-100*(int(r['wins'])-int(r['losses']))/(137*240))<1e-8
    c={r['reference']:r for r in read('contrasts') if r['pair']==pair}
    for k in c.keys()-{'random'}:
        for key,delta in [('rank1','delta_r1_pp'),('map','delta_map_pp')]:
            assert abs(float(arms['combined'][key])-float(arms[k][key])-float(c[k][delta]))<1e-8
    print(pair,float(c['stable']['r1_lo'])>0 and float(c['random']['delta_r1_pp'])>0)
