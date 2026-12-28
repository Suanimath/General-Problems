"""Launch other stationary branches with a constrained stop homotopy.

The homotopy is only used for finding optical prescriptions. At the endpoints
the marginal height and real-ray intersection equations are exactly those of
one of the physical refracting faces.
"""
from f4_kkt import *
def build_branch():
    s=Path('f4_kkt.cpp').read_text()
    def replace(a,b):
        nonlocal s
        assert s.count(a)==1,(s.count(a),a)
        s=s.replace(a,b)
    replace('  int face=5;', '''  int face=5,aim=5,last=5;
  T alpha=0;
  template<class U> U blend(U x,U y) const{return x*(1-alpha)+y*alpha;}''')
    replace('    face=index;', '''    aim=index;alpha=p[26];face=int(p[27]);last=max(face,aim);
    D targetA=0,targetB=0;''')
    replace('if(i==face){height=A;tancoef=Q;}','''if(i==face){height=A;tancoef=Q;}
      if(i==aim){targetA=A;targetB=Q;}''')
    replace('    efl=D(p[24],23);', '''    height=blend(height,targetA);tancoef=blend(tancoef,targetB);
    efl=D(p[24],23);''')
    replace('for(int j=0;j<=face;j++)q.forward(B(c[j].v),B(t[j].v),ratio[k][j],nullptr,nullptr,nullptr,j==face);',
        '''B x1,y1,x2,y2;
      for(int j=0;j<=last;j++){
        B a,b;
        q.forward(B(c[j].v),B(t[j].v),ratio[k][j],nullptr,&a,&b,j==last);
        if(j==face){x1=a;y1=b;}
        if(j==aim){x2=a;y2=b;}
      }
      q.x=blend(x1,x2);q.y=blend(y1,y2);''')
    replace('for(int j=0;j<12;j++)q.forward(c[j],t[j],ratio[k][j],r?r+j:nullptr,j==face?&fx:nullptr,j==face?&fy:nullptr,false);',
        '''D sx,sy;
    for(int j=0;j<12;j++){
      D a,b;
      q.forward(c[j],t[j],ratio[k][j],r?r+j:nullptr,&a,&b,false);
      if(j==face){fx=a;fy=b;}
      if(j==aim){sx=a;sy=b;}
    }
    fx=blend(fx,sx);fy=blend(fy,sy);''')
    replace('  D total=0,mx[12]{},tmp[12],ix,iy;', '''  D total=0,mx[12]{},tmp[12],ix,iy,dist[4];
  int jdist=0;
  if(!(sys.height.v>.06))return 0;
  T H[N][N]={};
  auto add=[&](const D&x,T f){
    for(int l=0;l<N;l++){
      T a=x.d[l]*f;
      for(int z=0;z<=l;z++)H[l][z]+=a*x.d[z];
    }
  };''')
    replace('for(int k=0;k<3;k++)for(int i=-2;i<m;i++){',
        '''if(field){
      if(!sys.shoot(si,co,0.,0.,1,ix,iy,nullptr))return 0;
      dist[jdist++]=iy/(sys.efl*(si/co))-1;
    }
    for(int k=0;k<3;k++)for(int i=-2;i<m;i++){''')
    replace('        sy=sy+iy*wt;', '''        add(ix,wt);add(iy,wt);
        sy=sy+iy*wt;''')
    replace('    total=total+', '''    add(sy,-1);
    total=total+''')
    replace('  return cnt/26;', '''  for(int i=0;i<12;i++)take(D(.997)-(sys.c[i].v>0?sys.c[i]:-sys.c[i])*b[i]);
  for(int i=0;i<4;i++){take(D(.01995)-dist[i]);take(D(.01995)+dist[i]);}
  take(D(50.5)-sys.efl);take(sys.fno-D(3.92));
  for(int i=0;i<N;i++)for(int j=0;j<N;j++)out[cnt++]=400000*H[max(i,j)][min(i,j)];
  return cnt;''')
    Path('runs/f4_branch.cpp').write_text(s)
    subprocess.run(['g++','-std=c++17','-DFAST','-O3','-march=native','-fPIC','-fno-math-errno','-shared',
                    'runs/f4_branch.cpp','-o','runs/f4_branch.so'],check=True)
@lru_cache(None)
def branchlib():
    lib=ct.CDLL('runs/f4_branch.so')
    lib.run.argtypes=library(True).run.argtypes
    return lib

# coordinates in which the trust regularizer is isotropic
sc=np.array(S,float)
def shifted(x,dx):
    u=x.copy();u[1:]+=sc*dx;return u
def position(x,start):
    return (x[1:]-start[1:])/sc
class Branch:
    def __init__(self,cfg,face=None):
        self.cfg=cfg
        self.home=cfg['slot']-6
        self.face=self.home if face is None else face
        self.model=Local(cfg);self.glass=self.model.glass.astype(float)
        self.origin=self.model.origin.astype(float)
        self.count=0
        self.horizon=np.zeros(62)
        self.horizon[self.model.ix]=self.model.target()
        self.names=[*ALL,'cap0','cap1','cap2','cap3','cap4','cap5','cap6','cap7','cap8','cap9','cap10','cap11',
                    'D7+','D7-','D10+','D10-','D12+','D12-','D14+','D14-','EFLhi','Flo']
        self.ix=np.r_[1:28,40:62]
        assert len(self.ix)==len(self.names)
    def values(self,x,quad=(5,12),alpha=1.):
        self.count+=1
        assert x.shape==(26,)
        p=np.r_[x,float(alpha),float(self.home)].astype(float)
        assert len(p)==28
        q=grid(*quad,True);out=np.empty(62*26+N*N)
        ok=branchlib().run(p.ctypes.data,self.glass.ctypes.data,q.ctypes.data,len(q),self.face,
                      self.cfg['rim_scale'],self.cfg['rim_extra'],out.ctypes.data)
        if not ok:return None
        assert ok==len(out)
        if not np.isfinite(out).all():return None
        z=out[:62*26].reshape(62,26);z[:,1:]*=sc
        # Only the mechanical margins are modified. The objective is optical.
        z[:,0]-=self.horizon
        H=out[62*26:].reshape(N,N)*sc[:,None]*sc[None,:]
        a=z[self.ix]
        return z[0,0],z[0,1:],a[:,0],a[:,1:],H

def smoke(key='f4c'):
    b=Branch(read(key));x=b.origin
    ref=b.model.eval(x,(16,64),True)
    for q in [(4,8),(5,12),(7,16),(10,24),(16,64)]:
        start=time.monotonic();v,g,c,A,H=b.values(x,q)
        print(q,time.monotonic()-start,v/625,c.min(),max(abs(g-ref[0,1:])),np.linalg.eigvalsh(H)[[0,-1]])
    assert abs(v-ref[0,0])<1e-12 and max(abs(g-ref[0,1:]))<1e-8
    assert vmax(c[:27]-ref[1:28,0])<1e-8
    u=np.random.default_rng(440121).normal(size=N);u/=np.linalg.norm(u)
    y=b.values(shifted(x,u*1e-6),(7,16));z=b.values(shifted(x,-u*1e-6),(7,16))
    v,g,c,A,H=b.values(x,(7,16))
    print('Finite check',vmax((y[2]-z[2])/(2e-6)-A@u),np.linalg.norm(((y[1]-z[1])/(2e-6)-H@u))/np.linalg.norm(H@u))
if __name__=='__main__'and sys.argv[1]=='build':build_branch();smoke()

def nonnegative(S,rhs):
    # Solve the dual convex quadratic with nonnegative constraint multipliers.
    p=np.zeros(len(rhs));support=[]
    D=np.sqrt(np.diag(S))
    for it in range(80):
        reduced=(rhs-S@p)/D
        reduced[support]=0
        if reduced.max()<1.e-11:return p
        j=int(np.argmax(reduced));support.append(j)
        while support:
            M=S[np.ix_(support,support)]
            trial=np.linalg.solve(M,rhs[support])
            if min(trial)>0:
                p[support]=trial;break
            current=p[support]
            alpha=np.ones(len(support))
            bad=trial<=0
            with np.errstate(invalid='ignore',divide='ignore'):
                alpha[bad]=current[bad]/(current[bad]-trial[bad])
            alpha=np.nan_to_num(alpha,nan=0)
            j=int(np.argmin(alpha))
            p[support]=current+alpha[j]*(trial-current)
            p[support.pop(j)]=0.
    return p
def qstep(g,H,c,A,mu,penalty,free):
    # primal Hessian acts on scaled coordinates
    R=H[:free,:free].copy()
    R.flat[::free+1]+=mu
    z=np.linalg.solve(R,np.column_stack((-g[:free],A[:,:free].T)))
    D=A[:,:free]@z
    S=D[:,1:].copy()
    S.flat[::len(c)+1]+=1/penalty
    lam=nonnegative(S,-D[:,0]-c)
    step=np.zeros(N)
    step[:free]=z[:,0]+z[:,1:]@lam
    return step,lam
def details(b,x,quad=(10,24),alpha=1.):
    e=b.values(x,quad,alpha)
    if e is None:return dict(status='trace_failed')
    v,g,c,A,H=e
    active=np.where(c<.00010)[0]
    a=sorted((b.names[i],float(c[i])) for i in active)
    return dict(status='ok',score=float(v/625),rms=float(np.sqrt(v)),margin=float(min(c)),contacts=a)
def short(d):
    return '{} {:.9f} {:.2g}'.format(d['status'],d.get('rms',-1),d.get('margin',-1))
def optimize(b,start,alpha,stages,anchor=None,free=23,report=False):
    origin=start.copy();x=origin.copy();steps=0
    def stress(x,c):
        t=0. if anchor is None else (anchor[0]@position(x,b.origin)-anchor[1])
        return .5*(penalty*np.sum(np.minimum(c,0.)**2)+(0. if anchor is None else anchor[2]*t*t)),t
    for n,m,penalty,gamma,count in stages:
        q=(n,m);ev=b.values(x,q,alpha)
        if ev is None:return None
        for j in range(count):
            v,g,c,A,H=ev
            g=g.copy();H=H.copy()
            extra,t=stress(x,c)
            if anchor is not None:
                u,h,wt=anchor
                g+=wt*t*u;H+=wt*np.outer(u,u)
            delta,prices=qstep(g,H,c,A,gamma,penalty,free)
            maxdx=vmax(delta)
            if maxdx<1.e-8:break
            scale=min(1.,.48/maxdx)
            if scale<1:delta*=scale
            p=shifted(x,delta)
            predicted=-(g@delta+.5*delta@H@delta+.5*penalty*(np.sum(np.minimum(c+A@delta,0.)**2)-np.sum(np.minimum(c,0.)**2)))
            if predicted<1.e-14 and maxdx<1.e-6:break
            candidate=b.values(p,q,alpha);steps+=1
            if candidate:
                trial=stress(p,candidate[2])[0]+candidate[0]
                ratio=(v+extra-trial)/max(1.e-19,predicted)
            else:ratio=-1.
            if ratio>.025:x=p;ev=candidate
            if ratio<.12:gamma=min(1.e6,gamma*5.)
            elif ratio>.75:gamma=max(.000001,gamma*.4)
            if gamma>=1.e6:break
        if report:print('stage',q,alpha,j,'gamma',gamma,short(details(b,x,q,alpha)),flush=True)
    return x

SNAP=[(5,12,8.,.13,24),(7,16,200.,.01,22)]
FULL=[(5,12,2.,.06,35),(7,18,24.,.015,42),(9,22,1000.,.008,36),(10,32,1.e6,.001,33)]
def modes(key='f4c'):
    z=np.load('runs/'+key+'_local.npz')
    e,W=np.linalg.eigh(z['restricted'].astype(float))
    U=z['tangent'].astype(float)
    return e,(U@W).T
def profile(prefix='f4eigen',first='0',last='4'):
    cfg=read('f4c')
    b=Branch(cfg);base=b.origin
    eig,dirs=modes()
    rec=[];values=[]
    for i in range(int(first),int(last)):
        for sign in (1,-1):
            u=sign*dirs[i]
            point=base.copy();prev=None;best=np.inf
            for j,distance in enumerate((.025,.08,.18,.35,.6,1.,1.6,2.45,3.8,5.6,8.,12.,18.)):
                y=optimize(b,point,1.,SNAP,(u,distance,5.))
                if y is None:break
                p=details(b,y)
                if p['status']!='ok':break
                t=float(u@position(y,base))
                release=(j in (3,6,9,12)or(t>distance and p['rms']<.22)or(prev and p['rms']<prev['rms']))
                point=y;before=short(p)
                row=dict(step=j,mode=i,sign=sign,target=distance,reached=t,profile=p,pull=5*(distance-t))
                saved=np.stack((y,y))
                if release:
                    a=optimize(b,point,1.,FULL)
                    if a is not None:
                        end=details(b,a,(16,64))
                        row['released']=end;saved[1]=a
                print(i,sign,j,'target',distance,'t',round(t,5),'profile',before,'released',short(row['released'])if 'released'in row else '',flush=True)
                values.append(saved);rec.append(row)
                if t<.5*distance or p['rms']>1.3 or p['margin']<-.06:break
                prev=p
            np.savez('runs/'+prefix+'.npz',eigs=eig,directions=dirs,paths=np.array(values))
            write(prefix,dict(range=[int(first),int(last)],records=rec,evals=b.count))
if __name__=='__main__'and sys.argv[1]=='profile':profile(*sys.argv[2:])

def stop_route(prefix='f4stop',start='f4c',faces='4,6,3,7,2,8,1,9,0,10,11,5',seed_file=''):
    cfg=read(start);rec=[];xs=[]
    for face in map(int,faces.split(',')):
        b=Branch(cfg,face)
        x=b.origin.copy() if not seed_file else np.load(seed_file)['x']
        a=0.;dt=.12;total=0
        while a<1 and total<70:
            t=min(1.,a+dt)
            total+=1
            result=optimize(b,x,t,SNAP)
            if result is not None:
                p=details(b,result,(9,22),t)
                ok=p['status']=='ok' and p['margin']>=-.012 and p['rms']<1.2
            else:ok=False
            if not ok:
                dt*=.45
                if dt<.001:break
                continue
            a=t;x=result;dt=min(.18,dt*1.3)
            print('stop',face,'blend',round(a,6),short(p),flush=True)
            rec.append(dict(face=face,blend=a,details=p))
            xs.append(x.copy())
        if a>=1:
            y=optimize(b,x,1.,FULL)
            out=details(b,y,(16,64))if y is not None else dict(status='trace_failed')
            if y is not None:xs.append(y);rec.append(dict(face=face,blend=1.,details=out,final=True))
            print('endpoint',face,short(out),flush=True)
        else:print('failed',face,'max',a,flush=True)
        np.savez('runs/'+prefix+'.npz',paths=np.array(xs))
        write(prefix,dict(source=start,records=rec))
if __name__=='__main__'and sys.argv[1]=='stops':stop_route(*sys.argv[2:])
