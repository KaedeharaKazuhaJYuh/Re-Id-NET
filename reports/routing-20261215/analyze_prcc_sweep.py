"""Recompute aggregate tables from a verified PRCC replay. No per-query exports."""
from pathlib import Path
import csv,json,sys,math
def analyze(src):
    z=json.loads(src.read_text(encoding='utf-8-sig'))
    r=z['results']; s=r['sweep']
    assert r['baseline_exact'] and z['paired_identities']==71 and z['seed']==29 and z['step']==120
    assert all(x['stable_full_order_exact'] for x in z['clean_forward_repeat'].values())
    rows=[]; gaps=[]
    for phase,E,D in [('clean',0,0),('rect',47,39),('vertical',17,3)]:
        ab,ba=[s[k][phase] for k in ('A\u2192B','B\u2192A')]
        m=r['matched']['phases'][phase]
        gaps.append(dict(phase=phase,original_gap_pp=(ba[0]['rank1']-ab[0]['rank1'])*100/71,**{k:m[k] for k in ('ab_pct','ba_pct','gap_pp')},ci_low=m['fixed_draw_identity_ci95'][0],ci_high=m['fixed_draw_identity_ci95'][1],draw_low=m['draw_range95'][0],draw_high=m['draw_range95'][1]))
        prev=D;prev_slots=0
        for i,k in enumerate((5,10,20,50,100)):
            pair=ab[i],ba[i]
            for seq in (ab,ba):
                a=seq[i]
                assert a['k']==k and a['D']+a['W']==a['E']==seq[0]['E']
                assert a['D']+a['recovered_from_D5']==seq[0]['D']
                assert a['pool_hits']-a['equal_hits']==a['union_only']-a['equal_only']
                assert a['rank1']==seq[0]['rank1'] and a['pool_hits']>=a['rank1']+a['W']
                if i:assert a['D']<=seq[i-1]['D'] and a['pool_hits']>=seq[i-1]['pool_hits']
            total=lambda key: sum(v[key] for v in pair)
            lost=total('D'); slots=round(total('mean_size')*71)
            assert total('E')==E and (i or lost==D)
            rows.append(dict(phase=phase,k=k,mean_images=slots/142,mean_identities=total('mean_distinct')/2,E=E,D=lost,W=E-lost,loss_share=lost/E if E else None,restored=D-lost,increment=prev-lost,added_slots=slots-prev_slots if i else None,union_hits=total('pool_hits'),equal_hits=total('equal_hits'),union_only=total('union_only'),equal_only=total('equal_only'),duplicates_per_lost=total('duplicate_negative_slots_on_D')/lost if lost else None))
            prev,prev_slots=lost,slots
    for tag,data in [('summary',rows),('gaps',gaps)]:
        with src.with_name(src.stem+'-'+tag+'.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    for row in rows[5:10]:print(row)
    print(gaps[1])
if __name__=='__main__':analyze(Path(sys.argv[1]))
