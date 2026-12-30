from verify import *
a=np.load('design.npz')
def expand():
 y=np.load('bge.npy');b=np.load('body.npy')
 i=a['idx'];L=a['L'];g=a['g'];h=a['share'];X=a['X']
 rows=[]
 for name,I,Y in [('본문',i,b),('본문차이',i,b-y[i]),('공동지도제외',np.flatnonzero(np.bincount(L)[L]==1),None),('중복정리',np.flatnonzero(a['keep']),None),('학위대학확인',np.flatnonzero(a['uni']>=0),None),('기존교수',np.arange(len(y)),None)]:
  if name=='기존교수':
   J=a['old'];I=np.flatnonzero(X[:,J,0].sum(1)>0)
  else:J=np.ones(len(h),bool)
  f=fit((y[I] if Y is None else Y)[:,J],X[I][:,J],L[I],g[I],h[J])
  rows.append(f.assign(모형=name))
 for key,t in [('예측만',a['pred']),('수작업만',g)]:
  I=np.arange(len(y)) if key=='예측만' else np.flatnonzero(a['man'])
  rows.append(fit(y[I],X[I],L[I],t[I],h).assign(모형=key))
 for key,H in [('확정계보',a['confirmed']),('확정추론계보',a['inferred'])]:
  rows.append(fit(y,H,L,g,h).assign(모형=key))
 return pd.concat(rows,ignore_index=True)
if __name__=='__main__':
 pd.testing.assert_frame_equal(expand(),pd.read_csv('sensitivity.csv'),atol=1e-10)
 print('OK')
