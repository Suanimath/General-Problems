from solve import *
def para(curv,d,n):
 A=np.eye(2)
 for i in range(12):
  b=n[i//2]
  P=curv[i]*(b-1)*(-1)**i
  u=d[i]/(b if i%2==0 else 1.)
  A=np.array([[1-u*P,u],[-P,1.]])@A
 return A
def assess(label):
 x=json.load(open(label+'.json'));assert x.get('slot',0)==MODE
 report=json.load(open(label+'.report.json'))
 assert report['eligible'] and report['official'] and not report['violations']
 z,I=load(label);g=G[I]
 y,a=ev(z,g,14)
 if "reserve" in x:
  from reserves import trace
  y,a=trace(np.r_[z,x['efl']],g,14,x)
 elif "efl" in x:
  if x["fno"]>4.0799:from fine import signed
  else:from sq import signed
  y,a=signed(np.r_[z,x["efl"]],g,14)
 D=y[:-41].reshape(5,-1)[:,:-1].reshape(5,3,-1)*np.sqrt(15)*1000
 mean=D.mean(1,keepdims=True)
 shared=np.sum(mean**2,axis=-1).mean()
 chrom=np.sum((D-mean)**2,axis=-1).mean()
 rms=np.linalg.norm(D.reshape(5,-1),axis=1)/np.sqrt(3)
 exact=np.array([r['rms_mm']*1000 for r in report['field_metrics']])
 m=np.mean((exact/25)**2)
 assert np.isclose(m,report['score'],rtol=1e-11,atol=0)
 print(label,m,25*np.sqrt(m),'field',exact.round(6),'delta_nm',np.round((rms-exact)*1000,6))
 print('shared,color',round(np.sqrt(shared),6),round(np.sqrt(chrom),6),'fractions',np.round(rms**2/sum(rms**2),3))
 c=a[:12];d=a[12:24]
 # Test d-line ABCD invariance over a large change in index using our independent matrix product.
 A=para(c,d,g[:,1]);testn=np.array([1.48,1.95,1.68,1.85,2.05,1.74])
 tc=c*np.repeat((g[:,1]-1)/(testn-1),2)
 td=d.copy();td[::2]*=testn/g[:,1]
 B=para(tc,td,testn)
 np.testing.assert_allclose(A,B,rtol=2e-11,atol=5e-13)
 print('ABCD maximum error',abs(A-B).max(),'EFL',-1/A[1,0])
 powers=(c[::2]-c[1::2])*(g[:,1]-1)
 print('d-line surface power sums per lens',powers.round(4),'Petzval',np.sum(powers/g[:,1]))
 print('gaps incl BFD',d[1::2].round(4),'centers',d[::2].round(4))
 print('active constraints',np.flatnonzero(y[-41:-1]<2e-5) if 'efl' in x else np.where(y[-41:]>1.e-13)[0])
 assert np.max(abs(rms-exact))<.001
if __name__=='__main__':assess(sys.argv[1])
