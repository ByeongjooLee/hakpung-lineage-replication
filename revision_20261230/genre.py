from pathlib import Path
import os
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
os.chdir(base)
R=base.parent/'data/derived_tables'
data=np.load('design.npz',allow_pickle=False)
names='지도교수 조부모 동문 3촌 계보내기타 계보밖같은대학 같은대학×계보'.split()
share=data['A_h']
m=len(share)
T=pd.read_csv(R/'theses.csv',keep_default_na=False)
P=pd.read_csv(R/'professors.csv',keep_default_na=False)
n=len(T)
g=data['A_t']
cl=data['A_L']
X=data['A_x'].astype(float).reshape(-1,7)
def resid(s):return s-s.mean(0)-s.mean(1)[:,None]+s.mean()
Y=resid(data['A_s'])

from scipy.special import erfc
Z=np.load('genre.npz')
man,labels=Z['manual'],Z['labels']
Y0=resid(Z['old'])
rows=[]
def model(name,mode='cell',sel=None,s=share,t=g,y=Y,w=None):
 I,J=np.where(np.ones_like(Y,dtype=bool) if sel is None else sel)
 xx=X[I*m+J];yy=y[I,J]
 if mode=='share':ctrl=(np.eye(5)[t[I],:,None]*s[J,None,:]).reshape(len(I),25)
 elif mode=='cell':ctrl=np.eye(25)[t[I]*5+s.argmax(1)[J]]
 else:ctrl=np.empty((len(I),0))
 if mode!='none':
  ctrl=ctrl[:,ctrl.sum(0)>0]
  if mode=='both':raise ValueError()
  weights=1 if w is None else w[I,None]
  def demean(arr):return arr-ctrl@np.linalg.solve(ctrl.T@(ctrl*weights),ctrl.T@(arr*weights))
  xx=demean(xx);yy=demean(yy[:,None]).ravel()
 else:weights=1
 inv=np.linalg.inv(xx.T@(xx*weights))
 co=inv@((xx*weights).T@yy)
 score=(xx*weights)*(yy-xx@co)[:,None]
 def meat(k):
  h=np.stack([np.bincount(k,weights=a)for a in score.T]);return h@h.T
 V=inv@(meat(cl[I])+meat(J)-meat(cl[I]*m+J))@inv
 se=np.sqrt(np.maximum(0,V.diagonal()))
 pv=erfc(abs(co/se)/np.sqrt(2));o=pv.argsort();adj=pv.copy();adj[o]=np.minimum(1,np.maximum.accumulate(pv[o]*np.arange(7,0,-1)))
 for k,a in enumerate(names):rows.append([name,len(I),len(np.unique(cl[I])),len(np.unique(J)),a,int(X[I*m+J,k].sum()),co[k],se[k],co[k]-1.96*se[k],co[k]+1.96*se[k],pv[k],adj[k]])
 print(name,len(I),np.round(co[[0,2,3,5]],6),np.round(adj[[0,2,3,5]],6),flush=True)
model('원모형','none')
model('장르비중','share')
model('최다장르조합')
model('수작업논문','share',sel=np.broadcast_to(man[:,None],Y.shape))
model('갱신서지','share',s=Z['alt'])
model('예측만','share',t=Z['pred'])
model('공동지도제외','share',sel=np.broadcast_to((np.bincount(cl)[cl]==1)[:,None],Y.shape))
model('원벡터','share',y=Y0)
same=(g[:,None]==share.argmax(1)[None,:])&(share.max(1)[None,:]>.5)&(g[:,None]!=0)
model('동일장르과반','share',sel=same)
model('동일장르과반_조합','cell',sel=same)
for i in [2,3]:model(labels[i]+'내부','cell',sel=same&(g[:,None]==i))
pd.testing.assert_frame_equal(pd.DataFrame(rows,columns='모형 쌍 전체논문 교수 관계 해당쌍 계수 표준오차 하한 상한 p Holm_p'.split()),pd.read_csv('전공통제_회귀분석.csv'),atol=1e-10)
print('OK',len(rows))
