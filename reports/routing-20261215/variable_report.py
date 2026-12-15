from pathlib import Path
import csv,json,sys
from variable_k import KS,PH
def summarize(data,old=None):
    rows=[]
    for ph in PH:
        arms=[d[ph] for d in data.values()]
        E=sum(a['E'] for a in arms)
        first=next((k for k in range(1,201) if 2*sum(v for a in arms for j,v in a['entry_hist'].items() if int(j)>k)<E),None)
        print(ph,'E',E,'first W>D within 200',first,'still missing at K=200',sum(v for a in arms for j,v in a['entry_hist'].items() if int(j)>200))
        for i,k in enumerate(KS):
            pair=[]
            for key,d in data.items():
                x=d[ph]['rows'][i];pair.append(x)
                if x['k']!=k or not x['pool_hits']<=x['oracle_hits']<=x['window_hits']:raise ValueError('oracle')
                if old is not None:
                    for a in old[key][ph]:
                        if a['k']==k and (a['D'],a['pool_hits'],round(a['mean_size']*71))!=(x['D'],x['pool_hits'],x['slots']):raise ValueError('old sweep changed')
            total=lambda key:sum(x[key] for x in pair)
            for name in ('fixed','mutual'):
                val=lambda key:sum(x['arms'][name][key] for x in pair)
                if val('hits')!=total('pool_hits')+val('gains')-val('losses'):raise ValueError('paired')
                rows.append(dict(phase=ph,k=k,arm=name,E=E,D=total('D'),W=E-total('D'),mean_slots=total('slots')/142,
                    base_hits=total('pool_hits'),oracle_hits=total('oracle_hits'),window_hits=total('window_hits'),hits=val('hits'),
                    gains=val('gains'),losses=val('losses'),random_expected=val('random_hits'),vs_random=val('hits')-val('random_hits'),
                    delta_map_pp=(val('ap_sum')-total('ap_sum'))*100/142,removed_positive=val('removed_positive'),
                    replacements=val('replaced'),rescued_D100=val('rescued_D100')))
    return rows
def main(path):
    read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
    z=read(path);old=read('prcc-sweep-20261215-123436-860.json')
    for k in ('manifest_sha256','seed','step','paired_identities','fit_performed','market_final_opened'):
        if z[k]!=old[k]:raise ValueError(k)
    data=z['results']['adaptive']
    if not z['results']['baseline_exact'] or data.keys()!=old['results']['sweep'].keys():raise ValueError('protocol')
    rows=summarize(data,old['results']['sweep'])
    with Path(path).with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main(sys.argv[1])
