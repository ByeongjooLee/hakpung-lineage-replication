"""OLS with an explicit constant, optional centered genre controls and two-way clustered covariance."""
import numpy as np
import pandas as pd
from scipy.special import erfc
names='지도교수 조부모 동문 3촌 계보내기타 계보밖같은대학 같은대학×계보'.split()
def holm(p):
 order=p.argsort()
 q=p.copy()
 q[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
 return q

def estimate(y,X,L,g,H=None,mask=None,center=True):
 y=y.astype(float)
 if center:
  y=y-y.mean(0)-y.mean(1,keepdims=True)+y.mean()
 n,m=y.shape
 i,j=np.where(np.ones_like(y,bool) if mask is None else mask)
 A=np.column_stack([np.ones(len(i)),X[i,j],y[i,j]])
 # Project out centered thesis-genre x professor-share controls.
 # Five genre shares sum to one. Drop one cell and include a constant.
 if H is not None:
  C=(np.eye(5)[g[i],:,None]*H[j,None,:]).reshape(len(i),25)[:,1:]
  C-=C.mean(0)
  A-=C@(np.linalg.pinv(C.T@C,rcond=1e-11)@(C.T@A))
  del C
 x=A[:,:8];v=A[:,8]
 assert np.linalg.matrix_rank(x.T@x)==8
 inv=np.linalg.inv(x.T@x)
 b=inv@(x.T@v)
 s=x*(v-x@b)[:,None]
 labels=np.unique(L[i],return_inverse=True)[1]
 def meat(keys):
  t=np.zeros((keys.max()+1,8))
  np.add.at(t,keys,s)
  return t.T@t
 V=inv@(meat(labels)+meat(j)-meat(labels*m+j))@inv
 se=np.sqrt(np.maximum(0,V.diagonal()))
 p=erfc(abs(b[1:]/se[1:])/np.sqrt(2))
 diff=b[1]-b[6]
 sd=np.sqrt(V[1,1]+V[6,6]-2*V[1,6])
 return pd.DataFrame(dict(관계=names,상수항=b[0],계수=b[1:],표준오차=se[1:],p=p,Holm=holm(p),논문=len(set(L[i])),지도관계=len(set(i)),교수=len(set(j)),비교쌍=len(i),지도대대학차이=diff,차이하한=diff-1.96*sd,차이상한=diff+1.96*sd))
