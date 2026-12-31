import numpy as np
from itertools import product

def joint(Y0,X,L,G):
 Y=Y0-Y0.mean(0)-Y0.mean(1,keepdims=True)+Y0.mean()
 x=X.astype(float);n=1451*545
 xx=np.einsum('nmk,nml->nkl',x,x);xy=(x*Y[:,:,None]).sum(1)
 sm=x.sum(0);xx0=xx.sum(0);xy0=xy.sum(0)
 pairs=[np.where(L==i)[0] for i in np.where(np.bincount(L)==2)[0]]
 b=[]
 for drop in product(*pairs):
  d=list(drop);S=sm-x[d].sum(0);u=S.sum(0)
  v=np.linalg.solve(xx0-xx[d].sum(0)-np.outer(u,u)/n,xy0-xy[d].sum(0)+S.T@Y[d].sum(0)/1451)
  if not b:
   from intercept_model import estimate
   z=np.delete(np.arange(len(L)),d)
   np.testing.assert_allclose(v,estimate(Y0[z],X[z],L[z],G[z]).계수,atol=1e-10)
  b.append(v)
 return np.array(b)
