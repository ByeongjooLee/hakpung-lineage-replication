from pathlib import Path
import pandas as pd
import numpy as np
from scipy.special import erfc
from intercept_model import holm,estimate
from resampling import run_tests
from joint import joint
base=Path(__file__).parent
d=pd.read_csv(base/'models.csv')
for _,a in d.groupby(['모형','표본']):
 assert len(a)==7
 p=erfc(np.abs(a.계수.to_numpy()/a.표준오차.to_numpy())/np.sqrt(2))
 np.testing.assert_allclose(holm(p),a.Holm,atol=1e-9)
c=d[(d.표본=='공통')&~d.모형.isin(['body','본문차'])]
assert len(c)==49
for _,a in c.groupby('모형'):
 assert a.계수.max()==a.iloc[0].계수 and a.iloc[0].차이하한>0
 assert (a[a.관계.isin(['지도교수','동문','3촌'])].Holm<.05).all()
assert (c[c.관계=='계보밖같은대학'].Holm<.05).sum()==3
r=pd.read_csv(base/'robustness.csv')
assert (r.loc[r.관계=='지도교수','q025']>0).all()
assert (pd.read_csv(base/'joint.csv').횟수==1024).all()
for _,a in pd.read_csv(base/'permutation.csv').groupby('검증'):
 np.testing.assert_allclose(holm(a.단측.to_numpy()),a.단측Holm,atol=1e-10)
# Verify the explicit-constant estimator against dense least squares on synthetic data.
rng=np.random.default_rng(123)
n,m=60,25
g=np.arange(n)%5
H=rng.dirichlet(np.ones(5),m)
Y=rng.normal(size=(n,m))
X=rng.integers(2,size=(n,m,7))
z=Y-Y.mean(0)-Y.mean(1,keepdims=True)+Y.mean()
C=(np.eye(5)[g,:,None,None]*H[None,None,:,:]).transpose(0,2,1,3).reshape(-1,25)
for h in (None,H):
 a=estimate(Y,X,np.arange(n),g,h)
 W=np.column_stack([np.ones(n*m),X.reshape(-1,7)])
 if h is not None:W=np.column_stack([W,C[:,1:]-C[:,1:].mean(0)])
 np.testing.assert_allclose(np.linalg.lstsq(W,z.ravel(),rcond=None)[0][:8],np.r_[a.상수항.iloc[0],a.계수],atol=1e-10)
print("OK",len(d),"coefficients, 7 methods, 3 university associations")
