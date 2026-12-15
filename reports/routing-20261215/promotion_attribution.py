import json,csv,sys
from pathlib import Path
src=Path(sys.argv[1])
data=json.loads(src.read_text(encoding='utf-8-sig'))['results']['promotion']
rows=[]
for ph,d in data.items():
    assert len(d)==48 and all(v['extra_correct']==0 and v['losses']==0 and v['map_pp']>=0 for v in d.values())
    for key,v in d.items():
        k,arm,mode=key.split('/')
        base=d[k+'/union/'+mode]
        if arm=='union':continue
        rows.append(dict(phase=ph,k=k,arm=arm,mode=mode,images=v['slots']/142,added=v['extra_coverage'],converted=v['extra_correct'],net_coverage=v['coverage']-base['coverage'],net_rank1=v['hits']-base['hits'],delta_map_vs_union=v['map_pp']-base['map_pp'],wins_vs_global=v['wins'],changed_images=v['flips'],vs_union_ci=v['vs_union_ci']))
    print(ph,'vs_union_differences',[(x['k'],x['arm'],x['mode'],x['net_rank1']) for x in rows if x['phase']==ph and x['net_rank1']])
    for k in ['5','adaptive','20']:
        x=d[k+'/fixed/grid']
        print(k,x['slots']/142,x['coverage'],x['hits'],x['extra_coverage'],x['wins'],x['map_pp'])
with src.with_name(src.stem+'-attribution.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
