"""공개된 집계값으로 보정 유의확률과 표 10·11의 주요 결과를 확인한다."""
from pathlib import Path
import pandas as pd
import numpy as np
import json
from scipy.special import erfc
d=Path(__file__).resolve().parent
for name,n in [('results',154),('sensitivity',70)]:
    a=pd.read_csv(d/(name+'.csv'))
    assert len(a)==n
    for i in range(0,n,7):
        g=a.iloc[i:i+7]
        p=erfc(abs(g.계수/g.표준오차).to_numpy()/np.sqrt(2))
        o=p.argsort()
        np.testing.assert_allclose(g.Holm.to_numpy()[o],np.minimum(1,np.maximum.accumulate(p[o]*np.arange(7,0,-1))),atol=1e-12)
        np.testing.assert_allclose(g.지도대대학차이,g.계수.iloc[0]-g.계수.iloc[5],atol=1e-12)
    if name=='results':
        s=a[(a.표본=='공통')&a.장르통제]
        t=s[s.관계=='지도교수']
        assert len(t)==7 and (t.Holm<.05).all() and (t.차이하한>0).all()
        assert (s[s.관계=='계보밖같은대학'].Holm<.05).sum()==3
        print(t[['모형','논문','계수','Holm']].to_string(index=False))
for name in ['ko_sroberta','bge_m3','e5_large']:
    x=json.loads((d/(name+'.json')).read_bytes())
    for v in x['pairs'].values():
        np.testing.assert_allclose(v['obs']/v['null'],v['ratio'])
    print(name,x['stable'],x['members'],x['joint'])
print('OK')
