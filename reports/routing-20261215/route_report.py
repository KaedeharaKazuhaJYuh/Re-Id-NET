import json,sys
from pathlib import Path
from market_mechanism import PH

def verify(z,ref):
    if (z['n'],z['gallery'],z['seed'],z['step'])!=(120,1859,29,120):raise ValueError('protocol')
    for name,m in [('adaptive','one'),('guard','guard')]:
        for ph in (*PH,'pooled'):
            r=z['results'][name][ph]
            for label,key in [('base','base'),('k5','5/union/one'),('k20','20/union/one')]:
                for i in [0,1]:
                    expected=ref[ph]['adaptive/union/'+m]['mean'][i]
                    if abs(r['mean'][i]-expected)>1e-6 or abs(r[label][i][0]-100*(expected-ref[ph][key]['mean'][i]))>1e-4:
                        raise ValueError((name,ph,label))
            if ph!='pooled':
                w,l=[sum(pair) for pair in zip(r['agree'],r['disagree'])]
                if w-l!=round(r['base'][0][0]*1.2):raise ValueError('event balance')
                if name=='guard' and r['agree']!=[0,0]:raise ValueError('guard')
if __name__=='__main__':
    read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
    z=read(sys.argv[1])
    verify(z,read('market-mechanism-20261215-132006-848.json')['results'])
    for k,r in z['results'].items():print(k,r['pooled'])
