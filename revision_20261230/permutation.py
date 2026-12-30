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
from scipy.sparse import csr_matrix
import sys
suffix=sys.argv[1] if len(sys.argv)>1 else ''
assert suffix in ('','_중복민감도')
key='K' if suffix else 'D'
a={k:data[key+'_'+k] for k in ('x','t','h','uni','year','L','s')}
a['x']=a['x'].astype(float)
x=a['x'];g=a['t'];H=a['h'];uni=a['uni'];year=a['year'];adv=x[:,:,0].argmax(1)
_,cl=np.unique(a['L'],return_inverse=True)
rng=np.random.default_rng(20261230)
names='지도교수 조부모 동문 3촌 계보내기타 계보밖같은대학 같은대학×계보'.split()
out=[]
for period in [False,True]:
 blocks={}
 for r in np.where((uni!='')&(np.bincount(cl)[cl]==1))[0]:blocks.setdefault((uni[r],g[r],year[r]//5 if period else 0),[]).append(r)
 groups=[k for k in blocks.values() if len(set(adv[k]))>1]
 ix=np.array(sum(groups,[]));N=len(ix)
 y=a['s'][ix];y=y-y.mean(0)-y.mean(1,keepdims=True)+y.mean()
 t=g[ix];xx=x[ix].reshape(-1,7)
 ctrl=(np.eye(5)[t,:,None,None]*H[None,None,:,:]).transpose(0,2,1,3).reshape(-1,25)
 z=xx-ctrl@np.linalg.pinv(ctrl.T@ctrl)@(ctrl.T@xx)
 inv=np.linalg.inv(z.T@z)
 x1=csr_matrix(xx.T);corr=(xx-z).T@y.ravel()
 group=np.repeat(np.arange(len(groups)),list(map(len,groups)))
 def run(p):return inv@(x1@y[p].ravel()-corr)
 obs=run(np.arange(N))
 vals=np.array([run(np.argsort(group+rng.random(N))) for _ in range(4999)])
 mu=vals.mean(0);p=(1+(np.abs(vals-mu)>=abs(obs-mu)).sum(0))/5000
 o=np.argsort(p);q=p.copy();q[o]=np.minimum(1,np.maximum.accumulate(p[o]*np.arange(7,0,-1)))
 print(period,N,len(groups),obs.round(5),p,q,flush=True)
 for i,n in enumerate(names):out.append([period,N,len(groups),n,obs[i],mu[i],p[i],q[i]])
pd.testing.assert_frame_equal(pd.DataFrame(out,columns='5년추가 논문 층 관계 계수 순열평균 양측p Holm_p'.split()),pd.read_csv('층내순열'+suffix+'.csv'),atol=1e-10)
print('OK',key)
