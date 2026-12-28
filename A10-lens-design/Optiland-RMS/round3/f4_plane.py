"""Physical stop in an air interval, with joint longitudinal stop optimization.

Generate the analytic derivative of the plane-intersection equation alongside
the existing continuation from a spherical lens stop. Only alpha=1 has the
physical air stop. Reduced coordinates use x[24] for the axial fraction,
holding the focal length fixed and strictly above the original lower bound.
"""
import f4_colour as col
from f4_colour import *

def build():
    src=Path('runs/f4_chroma.cpp').read_text()
    def sub(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    sub('  T alpha=0;','  T alpha=0;\n  D fraction;')
    sub('    D targetA=0,targetB=0;','    D targetA=0,targetB=0;fraction=D(p[24],23);')
    sub('if(i==aim){targetA=A;targetB=Q;}',
        'if(i==aim){targetA=A+C*t[i]*fraction;targetB=Q+W*t[i]*fraction;}')
    sub('efl=D(p[24],23);','efl=D(p[28]);')
    sub('&a,&b,j==last);','&a,&b,j==last && j!=aim);')
    sub('if(j==aim){x2=a;y2=b;}', '''if(j==aim){
          B L=B(t[j].v*(1-fraction.v))/q.w;
          x2=q.x-L*q.u;y2=q.y-L*q.v;
        }''')
    sub('if(j==aim){sx=a;sy=b;}','''if(j==aim){
        D L=t[j]*(D(1)-fraction)/q.w;
        sx=q.x-L*q.u;sy=q.y-L*q.v;
      }''')
    sub('take(sys.efl-D(49.5));take(D(4.08L)-sys.fno);',
        'take(sys.fraction);take(D(1)-sys.fraction);')
    sub('take(D(50.5)-sys.efl);take(sys.fno-D(3.92));',
        '''D left=sys.stop.v<b[face].v?sys.stop:b[face];
  D right=sys.stop.v<b[face+1].v?sys.stop:b[face+1];
  D tol=D((1.-sys.alpha)*20.-1.e-9);
  take(sys.t[face]*sys.fraction-sag(sys.c[face],left)+tol);
  take(sys.t[face]*(D(1)-sys.fraction)+sag(sys.c[face+1],right)+tol);''')
    Path('runs/f4_plane.cpp').write_text(src)
    subprocess.run(['g++','-std=c++17','-DFAST','-march=native','-O3','-fno-math-errno','-fPIC','-shared',
               'runs/f4_plane.cpp','-o','runs/f4_plane.so'],check=True)

@lru_cache(None)
def module():
    h=ct.CDLL('runs/f4_plane.so');h.run.argtypes=[*library(True).run.argtypes,ct.c_void_p]
    return h
class Air(Branch):
    def __init__(self,cfg,face):
        assert face in (1,3,5,7,9)
        super().__init__(cfg,face)
        self.origin[24]=.5
        self.horizon[26:28]=1.e-6
        self.names[25:27]=['frac+','frac-']
        self.names[-2:]=['plane approach','plane exit']
    def raw(self,x,g,q,alpha):
        self.count+=1
        z=np.empty(62*26+N*N);quad=grid(*q,True);m=len(quad)
        p=np.r_[x,float(alpha),float(self.home),self.cfg['efl']].astype(float)
        rays=np.empty((5,m*3,3))
        assert g.flags.c_contiguous and g.shape==(6,3) and g.dtype==float
        ret=module().run(p.ctypes.data,g.ctypes.data,quad.ctypes.data,m,self.face,
                     1.,self.cfg['rim_extra'],z.ctypes.data,rays.ctypes.data)
        if not ret:return None
        assert ret==len(z)
        if not np.isfinite(z).all():return None
        raw=z[:62*26].reshape(62,26);raw[:,1:]*=sc
        raw[:,0]-=self.horizon
        H=z[62*26:].reshape(N,N)*sc[:,None]*sc[None,:]
        a=raw[self.ix]
        return (raw[0,0],raw[0,1:],a[:,0],a[:,1:],H),rays
    def values(self,x,quad=(5,12),alpha=1.):
        p=self.raw(x,self.glass,quad,alpha)
        return None if p is None else p[0]

def plane_probe(b,x,g,q):
    ev,rays=b.raw(x,g,q,1.)
    rays[:,:,1]-=np.sum(rays[:,:,1]*rays[:,:,2],axis=1)[:,None]
    r=(rays[:,:,:2]*np.sqrt(2.e5*rays[:,:,2:3])).reshape(-1)
    assert abs(r@r-ev[0])<1.e-11
    return r,ev[2]
def plane(key='f4c',face=5):
    cfg=read(key)
    cfg.update(cement=False,reserve=1.e-8,gap=1.e-8,rim_scale=1.,rim_extra=1.e-8,efl=49.50000001,fno=4.079999999)
    if cfg['slot']<6:cfg['slot']=11
    return Air(cfg,face)
def plane_opt(b,x,alpha,stages):
    return optimize(b,x,alpha,stages,free=24)
def anchored(key):
    label,face=key.split('-')
    b=plane(label,int(face));x=b.origin.copy()
    x=plane_opt(b,x,1.,FULL)
    print('physical',label,face,x[24],short(details(b,x,(16,64))),flush=True)
    return b,x

def smoke():
    b=plane('stop03');cfg=read('stop03')
    b.cfg['efl']=cfg['efl'];x=b.origin.copy();x[24]=cfg['z'][23]/10;x[25]=cfg['fno']
    d=details(b,x,(16,64));print('stop03',cfg['proxy_um'],d,flush=True)
    assert abs(cfg['proxy_um']-d['rms'])<2.e-7
    b=plane('f4c',3)
    x=b.origin.copy()
    assert abs(details(b,x,(16,64),0.)['rms']-.16863459045)<1.e-6
    # At a finite-length air gap check the stop derivative by central differences.
    h=1.e-6;u=np.zeros_like(x);u[24]=h
    v,g,c,A,H=b.values(x,(7,16),.06)
    p=b.values(x+u,(7,16),.06);m=b.values(x-u,(7,16),.06)
    gdiff=abs((p[0]-m[0])/(2*h)*sc[23]-g[23])
    cdiff=max(abs((p[2]-m[2])/(2*h)*sc[23]-A[:,23]))
    print('fraction derivative',g[23],'err',gdiff,cdiff)
    assert gdiff<3.e-5 and cdiff<3.e-6
def through(key='f4c',label='f4air',s='5,3,7,1,9'):
    paths=[];out=[]
    for face in map(int,s.split(',')):
        b=plane(key,face);x=b.origin.copy()
        a=0.;step=.19
        for i in range(60):
            t=min(1.,a+step)
            y=plane_opt(b,x,t,SNAP)
            p=None if y is None else details(b,y,(9,20),t)
            if not p or p['status']!='ok' or p['rms']>.9 or p['margin']<-.01:
                step*=.45
                if step<.001:break
                continue
            x=y;a=t;step=min(.25,step*1.3)
            if t==1.:
                x=plane_opt(b,x,1.,FULL)
                p=details(b,x,(16,64),a)
            print(key,face,round(a,6),x[24],short(p),flush=True)
            paths.append(x.copy())
            out.append(dict(face=face,blend=a,fraction=float(x[24]),details=p))
            if a==1.:break
        np.savez('runs/'+label+'.npz',paths=np.array(paths))
        write(label,dict(key=key,records=out))
if __name__=='__main__':
    if sys.argv[1]=='build':build();smoke()
    elif sys.argv[1]=='through':through(*sys.argv[2:])
    else:
        # Use the same spectral ranking as f4_colour on this stop topology.
        col.probe=plane_probe;col.anchor=anchored;col.optimize=plane_opt
        dict(design=col.design,run=col.run)[sys.argv[1]](*sys.argv[2:])
