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
from scipy.special import erfc
def double(x):return x-x.mean(0)-x.mean(1,keepdims=True)+x.mean((0,1))
def holm(p):
 o=np.argsort(p);a=p.copy();a[o]=np.minimum(1,np.maximum.accumulate(p[o]*np.arange(len(o),0,-1)));return a
def export(data,name):pd.DataFrame(data).to_csv(name+'.csv',encoding='utf-8-sig',index=False)
results=[];contrasts=[];frames={}
def fit(tag,L,y,xx,t,h=share,fe=False):
 y=double(y);xx=double(xx) if fe else xx.copy()
 n=len(L);cl=pd.factorize(np.array(L))[0]
 for k in np.unique(t):
  sel=t==k
  H=h-h.mean(0) if fe else h
  def project(a):
   z=a[sel].mean(0)
   a[sel]-=H@(np.linalg.pinv(H,rcond=1e-10)@z)
  project(xx);project(y)
 xx=xx.reshape(-1,7);y=y.ravel()
 inv=np.linalg.inv(xx.T@xx);co=inv@xx.T@y
 scores=((y-xx@co)[:,None]*xx).reshape(n,m,7)
 s=np.zeros((max(cl)+1,m,7));np.add.at(s,cl,scores)
 def meat(a):a=a.reshape(-1,7);return a.T@a
 V=inv@(meat(s.sum(1))+meat(s.sum(0))-meat(s))@inv
 se=np.sqrt(np.maximum(V.diagonal(),0));p=erfc(abs(co/se)/np.sqrt(2));adj=holm(p)
 for i,name in enumerate(names):
  results.append(dict(모형=tag,논문=len(set(L)),지도관계=n,비교쌍=n*m,관계=name,계수=co[i],표준오차=se[i],하한=co[i]-1.96*se[i],상한=co[i]+1.96*se[i],p=p[i],Holm_p=adj[i]))
 for i in [0,1,2,3]:
  dif=co[i]-co[5];sd=np.sqrt(V[i,i]+V[5,5]-2*V[i,5])
  contrasts.append(dict(모형=tag,관계=names[i]+'-계보밖같은대학',차이=dif,하한=dif-1.96*sd,상한=dif+1.96*sd,p=erfc(abs(dif/sd)/np.sqrt(2))))
 print(tag,len(set(L)),n,co.round(5),adj.round(5),flush=True)
 return co

def verify(rows,file):
 expected=pd.read_csv(file+'.csv')
 pd.testing.assert_frame_equal(pd.DataFrame(rows),expected,atol=1e-10,rtol=1e-8)
 print('OK',file,len(rows))
for tag in pd.read_csv('회귀.csv').모형.unique():
 key=tag.split('_')[0]
 fit(tag,data[key+'_L'],data[key+'_s'],data[key+'_x'].astype(float),data[key+'_t'],data[key+'_h'],key=='E')
verify(results,'회귀')
df=pd.DataFrame(contrasts)
df['Holm_p']=df.groupby('모형').p.transform(lambda a:holm(a.to_numpy()))
verify(df,'차이')
results=[]
for k,j,tag in [('B','C','동일표본'),('P','Q','중복후보제외')]:
 for v in ['_L','_x','_t','_h']:np.testing.assert_array_equal(data[k+v],data[j+v])
 fit(tag,data[k+'_L'],data[j+'_s']-data[k+'_s'],data[k+'_x'].astype(float),data[k+'_t'])
verify(results,'동일표본_본문빼기제목태그')
for f,col,rows,unique in [('theses','thesis_id',1434,1424),('professor_articles','kci_id',5967,5885),('student_articles','kci_id',9719,9349)]:
 t=pd.read_csv(R/(f+'.csv'))
 assert (len(t),t[col].nunique())==(rows,unique)
 if f=='theses':
  u=t[t.in_lexical_sample==1]
  assert (len(u),u.thesis_id.nunique())==(1145,1136)
 print('OK',f,rows,unique)
assert len(pd.read_csv('audit94.csv'))==94
