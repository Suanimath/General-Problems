"""ABCD-preserving split-to-contact surgery at E7/E8, fixed E3/E4 stop.
Directions (y,n*theta), in mm. Work with the matrix before propagation
to the sensor. The true image-plane offset need not be paraxial BFL.
"""
from x4contact import *
from optical import prescription,mtf
from pathlib import Path
from scipy.optimize import least_squares
from s4_lagrange import setup as standard

def read(src):
    cfg=json.loads(Path('models/'+src+'.json').read_text())
    assert cfg['slot']==13 and cfg['joint']
    z,I=load(src)
    return np.r_[z,cfg['efl'],cfg['fno']],I

def mat(a,I,stop=15,w=1):
    """Matrix immediately after surface 'stop' in the 16-slot frame."""
    A=Dm=1.;B=C=0.
    n=1.
    for j in range(stop+1):
        m=G[I[j//2],w] if not j%2 else 1.
        f=(m-n)*a[j]
        C-=f*A;Dm-=f*B
        if j<stop:
            t=a[16+j]/m
            A+=C*t;B+=Dm*t
        n=m
    return np.array([[A,B],[C,Dm]])

def restore(a,I,k,t7,t8,back=None):
    """Choose shared curvature and both thicknesses, recover three powers/gaps.
    B is the reduced propagation of the contact block.  Enforce B_total
    exactly by solving for the E6-E7 air gap unless back is specified.
    Solve A_total and C_total by the two outer powers.
    """
    n,m=G[I[6:],1]
    (A,B),(C,Dm)=mat(a,I)
    (a0,b0),(c0,d0)=mat(a,I,11)
    f=(m-n)*k
    u,v=t7/n,t8/m
    L=u+v-f*u*v
    b=(L+A*b0-B*a0)/(B*c0-A*d0) if back is None else back
    h=a0+b*c0
    z=(A-(1.-v*f)*h)/L
    l,r=(c0-z)/h,(z-f*(h+u*z)-C)/A
    q=a.copy()
    q[12:16]=l/(n-1.),k,k,r/(1.-m)
    q[27:31]=b,t7,0.,t8
    return q

def join2(x):
    """Use a zero-thickness identity inside each first glass only for AD."""
    a=merge(x)
    a[29]=0.
    a[14]=a[13] if len(x)==35 else a[13]*(20./x[56]-1.)/(20./x[53]-1.)
    return a

def physical2(x,I):
    s,j,R=joint(join2(x),I)
    assert s[12,1]==0. and abs(s[12,0]-s[13,0])<1.e-12
    return np.delete(s,12,axis=0),j,R


def coord(q,I,src):
    """q is in physical coordinates, normalized to scale=1, keep defocus."""
    A,C=mat(q,I)[:,0]
    z=np.r_[100*q[:16],q[16:31],0.,20.*(q[31]+A/C)]
    return np.r_[z,src[33:35]]

def opticalseed(src):
    from model import physical
    x,I=read(src)
    a=physical(x[:33],I,13,*x[33:35])
    T=mat(a,I);A,C=T[:,0]
    n,m=G[I[6:],1]
    p=(1.-n)*a[13];q=(m-1.)*a[14]
    k=(p+q-a[29]*p*q)/(m-n)
    g=a.copy();g[13:15]=k;g[29]=0.;g[27]+=1.56
    E=-1./mat(g,I)[1,0]
    print('naive',src,'R=',1/k,'E',E,'scaled',a[30]*x[33]/E,a[31]*x[33]/E,'BFL',-A/C,'gap',a[31],flush=True)
    for t in (0.,.20,.50,.80,1.):
        w=restore(a,I,k,a[28]+a[29]*t,a[30]+a[29]*(1.-t))
        seed=coord(w,I,x)
        aa=physical(seed[:33],I,13,*seed[33:])
        M=mat(aa,I)
        err=np.max(abs(M-T))
        assert err<1.e-10
        print('matched',t,err,aa[12:16].round(6),aa[27:32].round(6),sum(aa[16:32]),flush=True)
    return x,I,a,T,k

def diagnostic(src,dst):
    x,I,a,T,k=opticalseed(src)
    print('target',T.tolist(),'det',np.linalg.det(T),flush=True)
    for name,b in [('base',I),('clear',I.copy()),('lowiron',I.copy())]:
        if name!='base':b[7]=names.index('MISC:Rubin-'+name)
        d=mtf(joint(x,b),256);hd=mtf(joint(x,b),512)
        print(name,d['score'][0],hd['score'][0],np.min(d['absorption_only_transmission']),flush=True)
        Path('runs/'+dst+'_'+name+'.json').write_text(json.dumps(dict(source=src,glass=names[b[7]],at256=d,at512=hd),indent=1)+'\n')


class DoubleContact(Task):
    def evaluate(self,x,n,m):
        assert len(x)in(35,59,83) and self.slot==13 and self.lock[2]
        a=geom(join2(x),self.I,self.slot)
        if len(x)>35:
            assert np.max(abs(x[41:44]-coords[self.I[2]]))<1.e-10
            u,v=20./x[41]-1.,20./x[44]-1.
            a.j[:,5]+=v/u*a.j[:,6]
            a.j[:,41]+=x[5]*20.*v/(x[41]*u)**2*a.j[:,6]
            a.j[:,44]-=x[5]*20./(u*x[44]**2)*a.j[:,6]
            u,v=20./x[53]-1.,20./x[56]-1.
            a.j[:,13]+=v/u*a.j[:,14]
            a.j[:,53]+=x[13]*20.*v/(x[53]*u)**2*a.j[:,14]
            a.j[:,56]-=x[13]*20./(u*x[56]**2)*a.j[:,14]
        else:
            a.j[:,5]+=a.j[:,6]
            a.j[:,13]+=a.j[:,14]
        a.j[:,[6,14,21,29,31]]=0.
        idx=self.idx.copy();absorb=self.absorb.copy()
        if len(x)>35:idx[:,::2]=a.v[40:64].reshape(8,3).T
        if len(x)==83:
            assert np.max(abs(x[65:68]-alpha[self.I[2]]))<1.e-10
            absorb[:,::2]=a.v[64:].reshape(8,3).T
        idx[:,5]=idx[:,4];absorb[:,5]=absorb[:,4]
        idx[:,13]=idx[:,12];absorb[:,13]=absorb[:,12]
        p=np.array([[raw(a.v,self.slot,idx[w],absorb[w],t,self.nodes,22) for w in range(3)]for t in self.fields])
        pr=convert(p,a)
        other=convert(np.array([raw(a.v,self.slot,idx[1],absorb[1],t,self.nodes[:1],6)for t in self.extras]),a,primary=True)
        targets=cat([pr[1:,1,0,1],other[:,0,1]])/(a[37]*np.tan(np.deg2rad([*self.fields[1:],*self.extras])))-1.
        h=pr[:,:,:5,6:].ravel();h.v=h.v.reshape(-1,16);h.j=h.j.reshape(-1,16,len(x))
        magnify,extra=self.blank_buffer
        r=h[np.argmax(h.v,axis=0),np.arange(16)].sqrt()*magnify+extra
        R=r[::2].maximum(r[1::2]);R=R[np.arange(16)//2]
        ids=np.arange(16);ids[4:8]=np.argmax(R.v[4:8])+4
        ids[12:]=np.argmax(R.v[12:])+12;R=R[ids]
        c=a[:16];d=a[16:32]
        if np.any(abs(c.v)*R.v>.99999):raise ArithmeticError('cap')
        radius=-((-R[:-1]).maximum(-R[1:]))
        air=d[:-1]+sag(c[1:],radius)-sag(c[:-1],radius)
        h0=self.margin;cap=self.cap_limit;sel=np.array([1,3,7,9,11])
        weights=getattr(self,'energy_weights',grid(1)[1:-3,2])
        self.T=((2.*pr[:,:,5:,5]).exp()*weights).sum(2).ravel()
        cons=[d[::2]-(2.+h0),d[sel]-self.gap,air[::2]-(1.+h0),air[sel]-self.gap,cap-c*R,cap+c*R,
            d[-1]-(12.+h0),80.-2*h0-d.sum(0),self.dlimit-targets,self.dlimit+targets,self.T-self.floor]
        if getattr(self,'spot',False):
            # half-disk mirror pairs, centroid x=0 and common polychromatic y.
            X=pr[:,:,5:,0]
            Y=pr[:,:,5:,1]
            W=weights/3.
            mean=(Y*W).sum(2).sum(1)
            residual=cat([X*np.sqrt(2.*W),(Y-mean[:,None,None])*np.sqrt(2.*W)])
            M=mean
        else:
            residual,M=otf(a,self.slot,idx,absorb,pr,self.fields,n,m,energy_weights=weights)
        self.chief=pr.v[:,:,:5,:6]
        if hasattr(self,'cosine_channels'):
            cons.extend(self.cosine_channels(a,idx,absorb))
        return residual,cat(cons),M



def setup_rear(src,second=True,guard=.35,floor=.30,ds=.125):
    job,y=setup13(src,.1,floor,guard,step=ds)
    job.__class__=DoubleContact if second else Contact
    job.dlimit=.019998
    return job,y

def germ(src,dst,count='340',seed='707'):
    """Exact ABCD and AC-only seedlings, with physically linked powers.
    Screen real edge chief, rim and pupil before any optimizing step.
    """
    rng=np.random.default_rng(int(seed))
    x,I,a,T,k=opticalseed(src)
    job,_=setup_rear(src,ds=.625)
    oldT=a[28]+a[29]+a[30]
    store=[];fail={};accepted=[0,0]
    tic=time.monotonic();os.environ['WIDE_DISCRETE']='0'
    for j in range(int(count)):
        exact=j%2==0
        if j<6:
            u=a[28]+a[29]*(j//2)/2
            v=oldT-u;f=k
        else:
            u=2.00007+abs(rng.normal(0,1.0))
            v=2.00007+abs(rng.normal(0,.72))
            f=k+rng.uniform(-.09,.06)
        b=80.-.0005-sum(a[16:27])-a[31]-u-v
        z=restore(a,I,f,u,v,None if exact else b-(0 if j%4==1 else abs(rng.normal(0,1.))))
        if min(z[27],z[28],z[30])<=0. or max(abs(z[12:16]))>.112:continue
        y=coord(z,I,x);M=mat(z,I);e=abs(M-T)
        assert e[:,0].max()<1.e-10 and (not exact or e.max()<1.e-10)
        try:
            opt=physical2(y,I)
            for w in [1,0,2]:beam(*opt,30.,w,job.nodes[:5])
            r,g,_=job.evaluate(y,4,5)
        except (ValueError,ArithmeticError,AssertionError) as err:
            key=str(err)[:25];fail[key]=fail.get(key,0)+1;continue
        J=val(r);s=g.v;bad=np.minimum(s,0)
        if np.isfinite(J) and np.isfinite(s).all():
            p=(.003*abs(bad[:28]).sum()+.0007*abs(bad[28:62]).sum()+
               .05*np.linalg.norm(bad[62:-12])+.005*abs(bad[-12:]).sum())
            accepted[int(exact)]+=1
            store.append((J+p,exact,J,p,e.max(),s.min(),y))

    store.sort(key=lambda x:x[0])
    print('admissible ray samples / AC and exact ABCD',accepted,fail,'time',time.monotonic()-tic,flush=True)
    if store:
        values=np.array([a[:-1] for a in store])
        Y=np.array([a[-1] for a in store])
        print('best AC',values[values[:,1]==0.][:2],flush=True)
        print('best exact',values[values[:,1]==1.][:2],flush=True)
        np.savez('models/'+dst+'.npz',Y=Y,I=I,values=values,src=src,seed=int(seed),T=T)
        info=dict(source=src,n=int(count),seed=int(seed),timing=time.monotonic()-tic,rejected=fail,accepted_AC_ABCD=accepted,best=values[:4].tolist())
        Path('runs/'+dst+'_seed.json').write_text(json.dumps(info,indent=2)+'\n')


def validate(job,y,second=True,spot=True):
    job.spot=spot
    r,g,M=state(job,y,4,5)
    pred=job.chief.copy()
    rng=np.random.default_rng(5823)
    err=[];loss=[]
    for k in range(3):
        v=rng.normal(size=len(y))
        v[33:35]=0.;v[41:44]=0.;v[65:68]=0.
        v/=np.linalg.norm(v)
        h=6.e-7
        l,b,_=job.evaluate(y-h*v,4,5)
        u,d,_=job.evaluate(y+h*v,4,5)
        err.append(float(np.max(abs((d.v-b.v)/(2*h)-g.j@v))))
        if err[-1]>1.e-5:
            diff=(d.v-b.v)/(2*h)-g.j@v
            print('constraint check',[(int(i),round(diff[i],8),round(g.v[i],7))for i in np.argsort(abs(diff))[-4:]],flush=True)
        loss.append(float(abs((val(u)-val(l))/(2*h)-.25*r.v@(r.j@v))))
    x=geometry(job,y) if len(y)>35 else y
    s,j,R=(physical2 if second else joint)(x,job.I)
    rays=np.array([[beam(s,j,R,t,w,job.nodes[:5])for w in range(3)]for t in job.fields])
    rays[:,:,:,5]=np.log(rays[:,:,:,5])
    rt=float(np.max(abs(rays[:,:,:,:6]-pred)))
    print('check',spot,max(err),max(loss),rt,'M',val(r),'slack',min(g.v),flush=True)
    assert max(err)<1.e-4 and max(loss)<1.e-4 and rt<1.e-9
    return dict(spot=spot,err=max(err),loss=max(loss),rays=rt)

def seed_scan(src,dst,ntry='8',steps='62',floor='.3'):
    d=np.load('models/'+src+'.npz');y=d['Y']
    name=str(d['src']);job,_=setup_rear(name,ds=.5,floor=float(floor))
    job.spot=True
    assert np.array_equal(d['I'],job.I)
    ix=np.r_[0,np.argsort(-d['values'][:,5])[:2],np.arange(len(y))]
    ix=list(dict.fromkeys(ix))[:min(3,len(y))]
    if int(ntry)>3:ix+=list(np.linspace(3,len(y)-1,int(ntry)-3).round().astype(int))
    tick=time.monotonic()
    rows=[];good=[];checks=[]
    for i in ix:
        b=y[i].copy()
        job.zero=int(np.argmax(abs(b[:16])))
        if not checks:checks.append(validate(job,b))
        hist=[]

        try:
            b=join2(solve(job,b,4,5,int(steps),0,True,lm=1.e-5,limit=1.4,marker=hist))
            r,g,_=state(job,b,4,5)
            score=val(r)
            doc=dict(source_id=int(i),abc_exact=bool(d['values'][i,1]),spot=np.sqrt(score),slack=float(min(g.v)),profile=hist)
            if min(g.v)>-2.e-4:
                M=mtf(physical2(b,d['I']),64)
                doc['approx']=M['score'][0]
            good.append(b)
            rows.append(doc)
            print('screen',i,doc['spot'],doc['slack'],doc.get('approx'),round(time.monotonic()-tick,2),flush=True)
        except (ArithmeticError,ValueError,AssertionError,np.linalg.LinAlgError)as ex:
            print('fail',i,str(ex)[:120],flush=True)
    if good:
        order=np.argsort([r['spot']+10.*max(0.,-r['slack']) for r in rows])
        np.savez('models/'+dst+'.npz',Y=np.array(good)[order],I=d['I'],src=d['src'],ix=np.array([r['source_id'] for r in rows])[order])
        Path('runs/'+dst+'_scan.json').write_text(json.dumps(dict(src=src,checks=checks,rows=[rows[i] for i in order],seconds=time.monotonic()-tick),indent=2)+'\n')


def fit(src,dst,row='0',mode='normal',guard='.35',floor='.3',cap='.9965',extra='0'):
    """Staged constrained real MTF minimization. Single-contact control if row == -1."""
    row=int(row)
    pair=row>=0
    if pair:
        d=np.load('models/'+src+'.npz')
        y=d['Y'][row].copy()
        name=str(d['src'])
    else:
        name=src
        y=read(src)[0]
    assert dst.startswith('s4') and not Path('models/'+dst+'.json').exists()
    job,_=setup_rear(name,pair,float(guard),float(floor))
    if pair:assert np.array_equal(job.I,d['I'])
    job.cap_limit=float(cap)
    job.zero=int(np.argmax(abs(y[:16])))
    combine=join2 if pair else merge
    sim=physical2 if pair else joint
    t=time.monotonic()
    plans={'short':[(4,5,46,0),(5,6,32,0)],
           'normal':[(4,5,56,0),(5,6,35,0),(6,8,28,256),(8,10,25,256)],
           'wide':[(5,6,40,0),(6,8,27,256),(8,10,30,256),(10,12,22,256)],
           'high':[(8,10,20,256),(10,12,26,256)],'cheap':[(4,5,35,0)]}
    checks=validate(job,y,pair,False)
    trace=[]
    for n,m,steps,disk in plans[mode]:
        y=combine(solve(job,y,n,m,steps,disk,True,lm=2.e-6,marker=trace))
        print('fit',dst,n,val(state(job,y,n,m,disk)[0]),min(job.T.v),trace[-1]['slack'],time.monotonic()-t,flush=True)
    r,g,metric=state(job,y,n,m,disk)
    detail=dict(source=src,seed=row,config=name,joined=pair,guard=float(guard),floor=float(floor),cap=float(cap),checks=checks,
         solver=trace,elapsed=time.monotonic()-t,score=val(r),min_slack=min(g.v),T_min=float(min(job.T.v)))
    s=sim(y,job.I)
    try:
        for N in (256,512) if int(extra) else (256,):
            info=mtf(s,N)
            detail['at'+str(N)]=info
            print('grid',dst,N,info['score'][0],np.min(info['absorption_only_transmission']),flush=True)
    except (AssertionError,ValueError) as ex:print('invalid',str(ex)[:120])

    save(dst,y[:33],job.I,13,*y[33:35],joint=True,contact_after_element=3,
         contacts=[3,7] if pair else [3],predicted=val(r),gap=job.gap,margin=float(min(g.v)))
    np.savez('models/'+dst+'.npz',src=name,Y=y[None],I=job.I)
    Path('runs/'+dst+'_rear.json').write_text(json.dumps(detail,indent=1)+'\n')

