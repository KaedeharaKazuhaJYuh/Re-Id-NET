from promotion import DEPTH,ARMS,PH
from pathlib import Path
import json,csv,sys,math
def check(data,old):
    rows=[]
    expected={f'{k}/{a}/{m}' for k in (*DEPTH,'adaptive') for a in ARMS for m in ('grid','agree')}
    for ph in PH:
        if set(data[ph])!=expected:raise ValueError('missing arms')
        for key,z in data[ph].items():
            k,arm,mode=key.split('/')
            base=data[ph][k+'/union/'+mode]
            if z['hits']!=z['baseline']+z['wins']-z['losses'] or z['coverage']!=base['coverage']+z['extra_coverage']-z['dropped']:raise ValueError('paired totals')
            if not (0<=z['extra_correct']<=min(z['extra_coverage'],z['wins']) and z['hits']<=z['coverage']<=142 and z['slots']==base['slots']):raise ValueError('bounds')
            if z['baseline']!={'clean':125,'rect':81,'vertical':111}[ph] or not math.isclose(z['map_pp'],100*z['ap_delta_sum']/142,abs_tol=1e-8):raise ValueError('baseline')
            if k!='adaptive':
                pair=[next(x for x in d[ph]['rows'] if x['k']==int(k)) for d in old.values()]
                hits=sum(x['pool_hits'] if arm=='union' else x['arms'][arm]['hits'] for x in pair)
                if z['coverage']!=hits or z['slots']!=sum(x['slots'] for x in pair):raise ValueError(('pool mismatch',ph,key))
            if mode=='agree' and z['flips']>data[ph][k+'/'+arm+'/grid']['flips']:raise ValueError('gate')
            rows.append(dict(phase=ph,k=k,arm=arm,mode=mode,delta_rank1_pp=z['net']*100/142,vs_union=z['hits']-base['hits'],**z))
    return rows
def main(path):
    read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
    z=read(path);old=read('variable-k-20261215-124341-247.json')
    for key in ('manifest_sha256','seed','step','market_final_opened','fit_performed','paired_identities'):
        if z[key]!=old[key]:raise ValueError(key)
    if not z['results']['baseline_exact']:raise ValueError('parity')
    rows=check(z['results']['promotion'],old['results']['adaptive'])
    with Path(path).with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
    print(len(rows),'rows verified')
if __name__=='__main__':main(sys.argv[1])
