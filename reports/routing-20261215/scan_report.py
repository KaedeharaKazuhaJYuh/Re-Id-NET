from pathlib import Path
import sys,csv,json
from verifier_scan import DEPTH,WEIGHTS,PH
def check(data,ref,n=142):
    rows=[]
    for ph in PH:
        for k in (*DEPTH,'adaptive'):
            for arm in ('union','fixed','mutual'):
                old=ref[ph][f'{k}/{arm}/grid']
                for name in ('grid','stage2','trim'):
                    for w in WEIGHTS:
                        key=f'{k}/{arm}/{name}/{w}'
                        v=data[ph][key]
                        if v['n']!=n or v['coverage']!=old['coverage'] or v['extra']!=old['extra_coverage'] or v['baseline']!=old['baseline']:raise ValueError(('pool',ph,key))
                        if v['hits']!=v['baseline']+v['wins']-v['losses'] or v['converted']>v['wins']:raise ValueError('counts')
                        if sum(v[t] for t in ('local_wins','interior','other_block','incumbent_block'))!=v['extra']:raise ValueError('decomposition')
                        if not 0<=v['converted']<=v['oracle_any']<=v['extra']:raise ValueError('bounds')
                        if name=='grid' and w==.25:
                            for stat in ('wins','losses','hits'):
                                if v[stat]!=old[stat]:raise ValueError(('verifier',ph,key,stat))
                            if abs(v['ap_delta']-old['ap_delta_sum'])>1e-7 or v['converted']!=old['extra_correct']:raise ValueError('verifier parity')
                        rows.append(dict(phase=ph,k=k,arm=arm,local=name,weight=w,delta_map_pp=100*v['ap_delta']/n,**v))
    return rows
def main(path):
    read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
    z=read(path);ref=read('promotion-20261215-125701-156.json')
    for k in ('manifest_sha256','paired_identities','seed','step','fit_performed','market_final_opened'):
        if z[k]!=ref[k]:raise ValueError(k)
    if not z['results']['baseline_exact']:raise ValueError('baseline')
    rows=check(z['results']['scan'],ref['results']['promotion'])
    with Path(path).with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Verified',len(rows),'rows')
if __name__=='__main__':main(sys.argv[1])
