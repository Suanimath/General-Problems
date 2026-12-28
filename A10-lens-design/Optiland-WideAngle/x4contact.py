"""Collapse the two near-coincident spherical faces into one legal contact.

The common glass-glass surface is also the aperture stop. During the shape
derivative only, the 16-surface code represents the first copy as a zero-
length identity transfer inside glass 3. The independent pass and any export
use a single 15-surface system after deleting the duplicate. No artificial
material, coating, transmitted ray loss or stop mask is introduced.
"""
from x4safe import *
from optimize import geom,raw,convert,otf,D
from optical import beam,para

def merge(x):
    x=x.copy();x[21]=0.;x[31]=0.
    x[6]=x[5] if len(x)==35 else x[5]*(20./x[44]-1.)/(20./x[41]-1.)
    return x

def joint(x,I):
    a=merge(x)
    s,j,R=optical(a[:33],I,13,*a[33:35])
    assert j==5 and s[5,1]==0 and s[5,0]==s[6,0]
    return np.delete(s,5,axis=0),j,R

def sag(c,r):
    return c*r*r/(1.+(1.-(c*r)*(c*r)).sqrt())

class Contact(Task):
    def evaluate(self,x,n,m):
        assert len(x)in(35,59,83) and self.slot==13 and self.lock[2]
        a=geom(merge(x),self.I,self.slot)
        if len(x)>35:
            assert np.max(abs(x[41:44]-coords[self.I[2]]))<1.e-10
            u,v=20./x[41]-1.,20./x[44]-1.
            a.j[:,5]+=v/u*a.j[:,6]
            a.j[:,41]+=x[5]*20.*v/(x[41]*u)**2*a.j[:,6]
            a.j[:,44]-=x[5]*20./(u*x[44]**2)*a.j[:,6]
        else:a.j[:,5]+=a.j[:,6]
        a.j[:,[6,21,31]]=0.
        idx=self.idx.copy();absorb=self.absorb.copy()
        if len(x)>35:idx[:,::2]=a.v[40:64].reshape(8,3).T
        if len(x)==83:
            assert np.max(abs(x[65:68]-alpha[self.I[2]]))<1.e-10
            absorb[:,::2]=a.v[64:].reshape(8,3).T
        idx[:,5]=idx[:,4];absorb[:,5]=absorb[:,4]
        p=np.array([[raw(a.v,self.slot,idx[w],absorb[w],t,self.nodes,22) for w in range(3)]for t in self.fields])
        pr=convert(p,a)
        other=convert(np.array([raw(a.v,self.slot,idx[1],absorb[1],t,self.nodes[:1],6)for t in self.extras]),a,primary=True)
        targets=cat([pr[1:,1,0,1],other[:,0,1]])/(a[37]*np.tan(np.deg2rad([*self.fields[1:],*self.extras])))-1.
        h=pr[:,:,:5,6:].ravel();h.v=h.v.reshape(-1,16);h.j=h.j.reshape(-1,16,len(x))
        magnify,extra=self.blank_buffer
        r=h[np.argmax(h.v,axis=0),np.arange(16)].sqrt()*magnify+extra
        R=r[::2].maximum(r[1::2]);R=R[np.arange(16)//2]
        ids=np.arange(16);ids[4:8]=np.argmax(R.v[4:8])+4;R=R[ids]
        c=a[:16];d=a[16:32]
        if np.any(abs(c.v)*R.v>.99999):raise ArithmeticError('cap')
        radius=-((-R[:-1]).maximum(-R[1:]))
        air=d[:-1]+sag(c[1:],radius)-sag(c[:-1],radius)
        h0=self.margin;cap=self.cap_limit;sel=np.array([1,3,7,9,11,13])
        weights=getattr(self,'energy_weights',grid(1)[1:-3,2])
        self.T=((2.*pr[:,:,5:,5]).exp()*weights).sum(2).ravel()
        cons=[d[::2]-(2.+h0),d[sel]-self.gap,air[::2]-(1.+h0),air[sel]-self.gap,cap-c*R,cap+c*R,
            d[-1]-(12.+h0),80.-2*h0-d.sum(0),self.dlimit-targets,self.dlimit+targets,self.T-self.floor]
        residual,M=otf(a,self.slot,idx,absorb,pr,self.fields,n,m,energy_weights=weights)
        self.chief=pr.v[:,:,:5,:6]
        return residual,cat(cons),M

def test(job,x):
    r,g,a=state(job,x,4,5)
    pred=job.chief.copy()
    v=np.random.default_rng(2551).normal(size=len(x))
    h=7.e-7
    v[33:]=0.;v/=np.linalg.norm(v)
    l,b,_=job.evaluate(x-h*v,4,5)
    u,d,_=job.evaluate(x+h*v,4,5)
    e=float(np.max(abs((d.v-b.v)/(2*h)-g.j@v)))
    f=abs((val(u)-val(l))/(2*h)-.25*r.v@(r.j@v))
    s,j,R=joint(x,job.I)
    rays=np.array([[beam(s,j,R,t,w,job.nodes[:5])for w in range(3)]for t in job.fields])
    rays[:,:,:,5]=np.log(rays[:,:,:,5])
    err=float(np.max(abs(rays[:,:,:,:6]-pred)))
    print('check',e,f,err,'loss',val(r),'slack',min(g.v),flush=True)
    assert e<1.e-5 and f<1.e-6 and err<1.e-9
    return dict(max_error_constraint=e,loss_error=float(f),max_error_state=err)

def run(src,dst,floor='.63',strength='1',mode='quick'):
    assert dst.startswith(('x4','s4'))and not Path('models/'+dst+'.json').exists()
    job,y=setup13(src,.1,float(floor),float(strength),step=.125)
    job.__class__=Contact
    cfg=json.load(open('models/'+src+'.json'))
    if not cfg.get('joint'):
        n,m=G[job.I[2],1],G[job.I[3],1]
        p=(1.-n)*y[5]/100.;q=(m-1.)*y[6]/100.
        y[5]=100.*(p+q-y[21]*p*q)/(m-n)
    y=merge(y);job.zero=int(np.argmax(abs(y[:16])))
    plans=dict(quick=[(4,5,48,0),(5,6,32,0)],
          fine=[(5,6,28,0),(6,7,34,256),(8,10,28,256)],
          steady=[(6,8,26,256),(8,10,34,256)])
    schedule=plans[mode];trace=[];tick=time.monotonic()
    check=test(job,y)
    for n,m,cycles,disk in schedule:
        with contextlib.redirect_stdout(io.StringIO()):
            y=merge(solve(job,y,n,m,cycles,disk,True,lm=2.e-6,marker=trace))
        print(src,dst,n,trace[-1]['raw'],trace[-1]['slack'],trace[-1]['accepted'],flush=True)
    r,g,M=state(job,y,n,m,disk)
    s,j,R=joint(y,job.I)
    d=mtf((s,j,R),256)
    doc=dict(source=src,joint=True,estimate=d['score'][0],T_min=float(np.min(d['absorption_only_transmission'])),
         slack=float(min(g.v)),safety=float(strength),exposure=float(floor),elapsed=time.monotonic()-tick,
         check=check,steps=schedule,solver=trace,mtf=d)
    save(dst,y[:33],job.I,13,*y[33:35],joint=True,contact_after_element=3,predicted=val(r),gap=job.gap,margin=doc['slack'])
    Path('runs/'+dst+'_wave.json').write_text(json.dumps(doc,indent=1)+'\n')
    print('joint',dst,doc['estimate'],doc['T_min'],doc['slack'],round(doc['elapsed'],1),flush=True)
if __name__=='__main__':
    for spec in sys.argv[1:]:run(*spec.split(','))

