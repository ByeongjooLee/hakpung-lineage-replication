from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import erfc
import sys,os
os.chdir(Path(__file__).resolve().parent)
a=np.load('sample.npz')
names='지도교수 조부모 동문 3촌 계보내기타 계보밖같은대학 같은대학×계보'.split()
def holm(p):
 o=p.argsort();v=p.copy();v[o]=np.minimum(1,np.maximum.accumulate(p[o]*np.arange(len(p),0,-1)));return v
def fit(y,X,L,g,H):
 y=y.astype(float);y=y-y.mean(0)-y.mean(1,keepdims=True)+y.mean()
 n,m=y.shape
 x=X.astype(float)
 if H is not None:
  for t in np.unique(g):
   ix=g==t
   for v in [x,y]:v[ix]-=H@(np.linalg.pinv(H,rcond=1e-10)@v[ix].mean(0))
 x=x.reshape(-1,7);y=y.ravel()
 inv=np.linalg.inv(x.T@x);b=inv@(x.T@y)
 cl=np.unique(L,return_inverse=True)[1]
 s=np.zeros((cl.max()+1,m,7));np.add.at(s,cl,((y-x@b)[:,None]*x).reshape(n,m,7))
 def meat(z):z=z.reshape(-1,7);return z.T@z
 V=inv@(meat(s.sum(0))+meat(s.sum(1))-meat(s))@inv
 se=np.sqrt(V.diagonal());p=erfc(abs(b/se)/np.sqrt(2))
 d=b[0]-b[5];ds=np.sqrt(V[0,0]+V[5,5]-2*V[0,5])
 return pd.DataFrame(dict(관계=names,계수=b,표준오차=se,p=p,Holm=holm(p),논문=len(set(L)),지도관계=n,교수=m,지도대대학차이=d,차이하한=d-1.96*ds,차이상한=d+1.96*ds))
def calculate():
 rows=[];idx=a['idx']
 for name in 'bge ko_sroberta e5_large mpnet_multilingual tfidf lsa300 lda50'.split():
  y=np.load(name+'.npy')
  for tag,I in [('전체',np.arange(len(a['L']))),('공통',idx)]:
   if len(y)==len(idx) and tag=='전체':continue
   for adj in (False,True):
    f=fit(y if len(y)==len(I) else y[I],a['X'][I],a['L'][I],a['g'][I],a['share'] if adj else None)
    rows.append(f.assign(모형=name,표본=tag,장르통제=adj))
 return pd.concat(rows,ignore_index=True)
if __name__=='__main__':
 d=calculate()
 pd.testing.assert_frame_equal(d,pd.read_csv('results.csv'),atol=1e-10)
 print('OK',len(d))
