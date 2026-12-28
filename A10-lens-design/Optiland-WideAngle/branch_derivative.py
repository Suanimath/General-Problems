"""Exact derivative of the 256-grid complex pupil correlation on a smooth chart.

The ray trace and derivatives use the actual pupil grid and interpolation
lags. No quadrature or small-aberration expansion is used in this script.
"""
from branch_refine import *
import resource

def curve(old,new):
 start=json.load(open('models/'+old+'.json'));end=json.load(open('models/'+new+'.json'))
 assert start['slot']==end['slot']==4 and start['ids']==end['ids']
 assert abs(start['efl']-end['efl'])<2.e-7 and abs(start['fno']-end['fno'])<2.e-7
 x0=np.array(start['physical']);x1=np.array(end['physical'])
 I=load(old)[1];n=G[I,1]
 def x(t):
  q=(1.-t)*x0+t*x1
  E=(1.-t)*start['efl']+t*end['efl'];F=(1.-t)*start['fno']+t*end['fno']
  c=q[:16].copy();d=q[16:32].copy()
  # Solve final sphere power, preserving EFL and linearly interpolating
  # physical intervals, including the sensor plane.
  h=1.;u=0.
  for i in range(15):
   u-=c[i]*(n[i//2]-1.)*(1-2*(i%2))*h
   h+=u*d[i]/(n[i//2] if i%2==0 else 1.)
  c[15]=(u+1./E)/((1.-n[-1])*h)
  clear=(1.-t)*x0[23]*(1.-x0[33])+t*x1[23]*(1.-x1[33])
  return np.r_[100.*c,d[:15],10.*(1.-clear/d[7]),(d[15]-E*h)/.05,E,F]
 for j,v in enumerate([x0,x1]):
  a=x(j);u=physical(a[:33],I,4,a[33],a[34]);assert np.max(abs(u[:34]-v[:34]))<1.e-9
 return I,x

def score_derivative(old,new,tag,N=256):
 I,x=curve(old,new);z=x(0.)
 dz=x(1.e-25j).imag*1.e25
 job=Task(I,4,gap=.05,margin=.003);geom0=geom(z,I,4)
 da=geom0.j@dz
 a=D(geom0.v,da[:,None])
 probes=np.array([[0,0],[0,1],[0,-1],[1,0],[-1,0]],float)
 pix,mask=pixels(N);sample=np.vstack([probes,pix])
 lagmargin=[];gain=[];tables=[];freq=20.
 for field in [0.,10.,20.,30.]:
  out=np.zeros((2,5),complex)
  for w in [1,0,2]:
   # Batch into compact directional tangent columns before computing the wave.
   values=[]
   for b in range(0,len(sample),4096):
    h=raw(a.v,4,job.idx[w],job.absorb[w],field,sample[b:b+4096],6)
    values.append(np.stack([h[...,0],h[...,1:35]@da[:34]],axis=-1))
   h=np.concatenate(values)
   rays=D(h[...,0],h[...,1:])
   r=rays[5:];chief=rays[0]
   if w==1:reference=chief
   dx=r[:,0]-chief[0];dy=r[:,1]-chief[1]
   L=dx*r[:,2]+dy*r[:,3]
   R=(a[39]*a[39]+chief[1]*chief[1]).sqrt()
   q=(dx*dx+dy*dy-L*L)/R
   opd=r[:,4]-chief[4]-L+q/(1.+(1.-q/R).sqrt())
   phi=opd*(2.*np.pi/wl[w]);P=np.zeros((N,N),complex)
   P[mask]=np.exp(r[:,5].v+1j*phi.v)
   dP=np.zeros((2,N,N),complex)
   dP[0][mask]=P[mask]*r[:,5].j[:,0]
   dP[1][mask]=1j*P[mask]*phi.j[:,0]
   E=np.vdot(P,P).real
   dpower=2.*np.array([np.vdot(v,P).real for v in dP])
   for ch,du in enumerate([rays[1,3]-rays[2,3],rays[3,2]-rays[4,2]]):
    lag=(N-1)*freq*wl[w]/abs(float(du.v));dlag=-lag*float(du.j[0]/du.v)
    k=int(lag);s=lag-k;lagmargin.append(min(s,1.-s));assert 0<k<N-1
    def corr(l):
     X=P if ch==0 else P.T;U=dP if ch==0 else dP.transpose(0,2,1)
     C=np.vdot(X[l:],X[:-l])/E
     deriv=np.array([np.vdot(v[l:],X[:-l])+np.vdot(X[l:],v[:-l]) for v in U])/E-dpower*C/E
     return np.r_[C,deriv]
    b0=corr(k);b1=corr(k+1)
    cols=np.r_[(1.-s)*b0+s*b1,(b1[0]-b0[0])*dlag]
    if du.v>0.:cols=cols.conj()
    theta=(chief[1-ch]-reference[1-ch])*(-2.*np.pi*freq)
    out[ch]+=np.r_[cols,1j*theta.j[0]*cols[0]]*np.exp(1j*theta.v)/3.
  M=abs(out[:,0]);change=np.real(out[:,1:]*np.conj(out[:,0,None]))/M[:,None]
  gain.append(2.*(M-1.)[:,None]*change/8.)
  tables.append(M)
 gain=np.stack(gain);tables=np.stack(tables)
 score=np.mean((1.-tables)**2)
 eps=1.e-4
 def eval0(t):
  a0=x(t);arg=prescription(a0[:33],I,4,*a0[33:])
  return mtf(arg,N)['score'][0]
 central=(eval0(eps)-eval0(-eps))/(2.*eps)
 captured=dict(source=old,target=new,grid=N,MTF=tables.tolist(),score=float(score),
      derivative=float(gain.sum()),minimum_integer_lag_margin=float(min(lagmargin)),
      derivative_terms=dict(zip(['amplitude','phase','lag','color_registration'],gain.sum((0,1)).tolist())),
      directional_by_field=gain.sum((1,2)).tolist(),central_difference=float(central),step=eps,
      rel_difference=float(abs((central-gain.sum())/central)),
      peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
 print(captured)
 Path('runs/'+tag+'_derivative.json').write_text(json.dumps(captured,indent=2)+'\n')
 assert min(lagmargin)>1.e-7 and abs(gain.sum()-central)<2.e-8
if __name__=='__main__':score_derivative(*sys.argv[1:4],int(sys.argv[4]) if len(sys.argv)>4 else 256)
