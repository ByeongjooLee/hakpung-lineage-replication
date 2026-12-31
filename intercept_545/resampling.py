import numpy as np
import pandas as pd
from intercept_model import names

def run_tests(y, design, labels, genres, shares, university, year, rng, body=False):
 # Pass the same RNG to both calls. Genre blocks include a constant.
 n,m=y.shape
 X=design.astype(float).reshape(-1,7)
 cl=labels
 g=genres
 share=np.column_stack((np.ones(m),shares[:,1:]))
 def resid(s):return s-s.mean(0)-s.mean(1)[:,None]+s.mean()
 Y=resid(y)
 result={}
 def write(df,key):result[key]=df

 adv=X[:,0].reshape(n,m).argmax(1)
 assert np.all(X[:,0].reshape(n,m).sum(1)==1)
 uni=university
 G=np.eye(5)[g];H=share
 i,j=np.where(X.reshape(n,m,7).any(2))
 x=X[i*m+j]
 def fit(a,b):
  # weighted double centering, cross-products using 5 separate genre blocks
  w=a[i]*b[j]; B=G.T*a; D=b[:,None]*H
  u=Y@b/b.sum();v=a@Y/a.sum()
  z=Y[i,j]-u[i]-v[j]+a@u/a.sum()
  xx=x.T@(w[:,None]*x);xy=x.T@(w*z)
  by=B@Y
  cy=(by-B@u[:,None]-B.sum(1)[:,None]*(v-a@u/a.sum()))@D
  hh=np.linalg.inv(H.T@D)
  for l in range(5):
   if not B[l].sum():continue
   c=x.T@((w*(g[i]==l))[:,None]*H[j])
   r=c@hh/B[l].sum();xx-=r@c.T;xy-=r@cy[l]
  return np.linalg.solve(xx,xy)

 a=np.ones(n);b=np.ones(m)
 ref=fit(a,b)


 print('base',ref,flush=True)

 def omit(kind,keys):
  L=[]
  for key in keys:
   drop=adv==key if kind=='교수' else uni==key
   d=~np.isin(cl,cl[drop])
   h=np.arange(m)!=key if kind=='교수' else b.copy()
   L.append([key if kind=='교수' else key,'' if kind=='교수' else '',len(set(cl[~d])),int(m-h.sum()),*fit(d*a,h*b)])
  df=pd.DataFrame(L,columns=['제외','ID','제외논문','제외교수',*names]);write(df[names],kind+'별_순차제외')
  print(kind,len(df),df[names].min().round(6).values,df[names].max().round(6).values,flush=True)
 if not body:omit('교수',range(m))
 if not body:omit('대학',sorted(set(uni)-{''}))
 # permuting dissertation profiles is equivalent to reassigning complete advisor relation rows within strata
 from scipy.sparse import csr_matrix
 def perm(period=False):
  ok=(uni!='')&(np.bincount(cl)[cl]==1)
  blocks={}
  for r in np.where(ok)[0]:blocks.setdefault((uni[r],g[r],int(year[r])//5 if period else 0),[]).append(r)
  groups=[k for k in blocks.values() if len(set(adv[k]))>1]
  ix=np.array(sum(groups,[]));N=len(ix)
  y=resid(Y[ix]);t=g[ix];xx=X.reshape(n,m,7)[ix].reshape(-1,7)
  ctrl=(np.eye(5)[t,:,None,None]*H[None,None,:,:]).transpose(0,2,1,3).reshape(-1,25)
  ctrl=ctrl[:,ctrl.sum(0)>0]
  z=xx-ctrl@np.linalg.pinv(ctrl.T@ctrl)@(ctrl.T@xx)
  inv=np.linalg.inv(z.T@z)
  # ctrl.T@y does not change over permutations
  x1=csr_matrix(xx.T)
  corr=(xx-z).T@y.ravel()
  cuts=np.cumsum([0]+list(map(len,groups)))
  group=np.repeat(np.arange(len(groups)),np.diff(cuts))
  def run(p):return inv@(x1@y[p].ravel()-corr)
  obs=run(np.arange(N))
  assert np.allclose(obs,inv@z.T@y.ravel())
  vals=np.array([run(np.argsort(group+rng.random(N))) for _ in range(4999)])
  mu=vals.mean(0)
  p=(1+(np.abs(vals-mu)>=abs(obs-mu)).sum(0))/5000
  right=(1+(vals>=obs).sum(0))/5000
  tag=('본문' if body else '')+'순열_대학장르'+('5년' if period else '')
  write(pd.DataFrame(vals,columns=names),tag)
  write(pd.DataFrame(dict(관계=names,논문=N,대학=len(set(uni[ix])),층=len(groups),관측=obs,순열평균=mu,양측근사=p,단측=right)),tag+'_요약')
  print(tag,N,len(groups),len(set(uni[ix])),obs.round(6),mu.round(6),right,p,flush=True)
 if not body:perm();perm(True)
 for mode in ([] if body else ['이원','교수','논문']):
  def draw(k):return np.bincount(rng.integers(k,size=k),minlength=k).astype(float)
  vals=np.array([fit(draw(cl.max()+1)[cl] if mode!='교수' else a,draw(m) if mode!='논문' else b) for _ in range(1999)])
  write(pd.DataFrame(vals,columns=names),mode+'군집부트스트랩')
  print(mode,np.quantile(vals,[.025,.975],axis=0).round(6),flush=True)
 if body:perm(True)
 return result
