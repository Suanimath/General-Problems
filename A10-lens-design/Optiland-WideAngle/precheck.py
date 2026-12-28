"""Dense chief-ray, rim and 3-colour clearance checks on the independent tracer."""
from optical import *
def precheck(args,angles=np.arange(31),nr=96,margin=.001,fixed_faces=None):
 s,stop,radius=args;E,a,X=para(s,stop)
 u=np.arange(nr)*2*np.pi/nr
 p=np.vstack(([0.,0.],np.column_stack((np.sin(u),np.cos(u)))))
 rim=np.zeros(len(s));D=[];minL=1.e9
 for f in angles:
  for w in range(3):
   r=beam(s,stop,radius,f,w,p,rim)
   minL=min(minL,r[:,6].min())
   if w==1:D.append(0. if not f else r[0,1]/(E*np.tan(np.deg2rad(f)))-1)
 r=(1+margin)*np.sqrt(rim)
 if len(s)==17:r=np.delete(r,stop);s=s.copy();s[stop-1,1]+=s[stop,1];s=np.delete(s,stop,axis=0)
 if fixed_faces is not None:
  r=np.asarray(fixed_faces,dtype=float)
  assert r.shape==(16,) and (r>0).all()
  assert (r+1e-9>=np.delete(np.sqrt(rim),stop)).all()
 r=np.repeat(np.max(r.reshape(-1,2),axis=1),2)
 def sag(c,x):return c*x*x/(1.+np.sqrt(1.-(c*x)**2))
 c=s[:,0];t=s[:,1];h=np.minimum(r[1:],r[:-1])
 gap=t[:-1]+sag(c[1:],h)-sag(c[:-1],h)
 return dict(max_d=np.max(abs(np.array(D))),field=angles[np.argmax(abs(np.array(D)))],minL=minL,edge=np.min(gap[::2]),center=np.min(t[::2]),air=np.min(np.minimum(gap[1::2],t[1:-1:2])),ttl=t.sum(),bfd=t[-1],fno=E*a/(2*radius))
if __name__=='__main__':
 for label in sys.argv[1:]:
  print(label,{k:float(v)for k,v in precheck(get(label,False)).items()})
