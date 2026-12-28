"""Offline analytical cosines of incidence and refraction, including true aim.
The added observation channels are produced by a private derivative kernel.
They do not affect the official forward trace, pupil, or RMS convergence test.
"""
from s4_rear import *
from s4_matched import Control,runstage
from x4faceaudit import reverse
import ctypes as ct,subprocess,hashlib
from functools import lru_cache
from types import FunctionType
from x4glue import actual

@lru_cache(None)
def kernel():
    s=Path('wave.cpp').read_text()
    def edit(a,b):
        nonlocal s
        assert s.count(a)==1
        s=s.replace(a,b)
    edit('for(int i=0;i<rows-6;i++)o[','for(int i=0;i<min(16,rows-6);i++)o[')
    edit('double launches[2][22]',"""if(rows==54)for(int i=0;i<16;i++){
        o[(22+i)*(M+1)]=step[i].ca*step[i].ca;
        o[(38+i)*(M+1)]=step[i].cb*step[i].cb;
    }
    double launches[2][54]""")
    edit('double w[22]','double w[54]')
    edit('dv=dv*eta+v0*deta-',"""V dN=(p*c+P*dc)*(-1.);
      if(rows==54)w[22+i]=2*h.ca*(v0.dot(dN)+N.dot(dv));
      dv=dv*eta+v0*deta-""")
    edit('dv=dv-N*(U.dot(dv)/h.cb);',"""dv=dv-N*(U.dot(dv)/h.cb);
      if(rows==54)w[38+i]=2*h.cb*(U.dot(dN)+N.dot(dv));""")
    sig=hashlib.sha256(s.encode()).hexdigest()[:14]
    so=Path('runs/s4_snell_'+sig+'.so')
    if not so.exists():
        tmp=so.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-x','c++','-std=c++17','-O3','-march=native','-fPIC','-shared','-','-o',str(tmp)],input=s.encode(),check=True)
        tmp.replace(so)
    lib=ct.CDLL(str(so))
    for f in (lib.slope,lib.spectrum,lib.attenuation):
        f.argtypes=[ct.c_int]*3+[ct.c_double]+[ct.c_void_p]*5
    return FunctionType(raw.__code__,dict(raw.__globals__,wave=lib),raw.__name__,raw.__defaults__)


class WithSnell(DoubleContact):
    ca=.16
    cb=.16
    def cosine_channels(self,a,idx,absorb):
        beam_slope=kernel()
        p=np.array([[beam_slope(a.v,self.slot,idx[w],absorb[w],t,self.nodes[:5],54) for w in range(3)] for t in self.fields])
        data=convert(p,a)[:,:,:,22:]
        # At a shared face read incidence before the identity and transmission
        # after the true refraction. The dummy index itself is held fixed in
        # the column-wise AD, so the inner incidence has a spurious derivative.
        keep=np.setdiff1d(np.arange(16),[5,13])
        incident=np.setdiff1d(np.arange(16),[6,14])
        self.cos2=data.v[:,:,:,np.r_[incident,16+keep]].copy()
        data=data.ravel()
        data.v=data.v.reshape(-1,32);data.j=data.j.reshape(*data.v.shape,-1)
        cols=np.r_[incident,16+keep]
        rows=np.argmin(data.v[:,cols],axis=0)
        self.events=rows
        return [data[rows,cols]-np.repeat(np.array([self.ca,self.cb])**2,len(keep))]
def loadjob(src,guard=.35,floor=.3,cap=.9965,ct=.12):
    cfg=json.loads(Path('models/'+src+'.json').read_text())
    assert cfg['contacts']==[3,7]
    job,y=setup_rear(src,True,guard,floor)
    job.__class__=WithSnell
    job.cap_limit=cap;job.ca=ct;job.cb=ct
    return job,join2(y)

def check(src):
    job,x=loadjob(src)
    r,g,_=state(job,x,4,5)
    point=np.sqrt(job.cos2)
    s,j,R=physical2(x,job.I)
    mark=np.unravel_index(point.argmin(),point.shape)
    print('nearest',src,point[mark],mark,'slack',min(g.v),val(r),flush=True)
    real=[];delta=[]
    for a,f in enumerate(job.fields):
        for w in range(3):
            obs=reverse(s,j,R,f,w,job.nodes[:5])
            error=max(abs(np.r_[obs['cos_incident'],obs['cos_transmitted']]-point[a,w].min(0)))
            assert error<1.e-7
            real.append(obs);delta.append(float(error))

    # Differences across a grazing caustic have no two-sided domain.
    # Verify the regular point reached after the cosine continuation.
    if point.min()<.005:
        Path('runs/'+src+'_snell.json').write_text(json.dumps(dict(src=src,ray=real,error=delta,
             min_cos=float(point.min()),near_grazing=True),indent=2)+'\n')
        print('grazing',max(delta),flush=True)
        return
    diag=validate(job,x,True,True)
    # Check variable refractive-index and optical-depth derivatives too.
    from model import transfer
    y=np.r_[transfer(x[:33],G[job.I],np.full((8,3),1.65)),x[33:],coords[job.I].ravel(),alpha[job.I].ravel()]
    spec=validate(job,y,True,True)
    print('reverse check',max(delta),flush=True)
    Path('runs/'+src+'_snell.json').write_text(json.dumps(dict(src=src,ray=real,error=delta,difference=diag,spectral=spec),indent=2)+'\n')

def stabilize(src,dst,ct='.12',floor='.30',guard='.35',cycles='1',seed='-',row='0'):
    job,y=loadjob(src,float(guard),float(floor),ct=float(ct))
    if seed!='-':
        p=np.load('models/'+seed+'.npz')
        assert np.array_equal(p['I'],job.I)
        y=p['Y'][int(row)].copy()
    job.zero=int(np.argmax(abs(y[:16])))
    plan=[(4,5,0,66,False,3.e-5),(5,6,0,50,False,6.e-6),(6,8,256,40,False,4.e-6),(8,10,256,30,False,8.e-7)]
    if seed!='-':plan.insert(0,(4,5,0,216,True,1.e-5))
    stats=[]
    for n,m,disk,cnt,spot,ridge in plan:
        y,info=runstage(job,y,True,n,m,disk,int(cnt*float(cycles)),spot,ridge)
        stats.append(info)
        print(dst,n,info['final'],np.sqrt(job.cos2.min()),info['elapsed'],flush=True)
    r,g,_=state(job,y,8,10,256)
    z=dict(source=src,ct=float(ct),slack=float(g.v.min()),cos_min=float(np.sqrt(job.cos2.min())),T_min=float(min(job.T.v)),trace=stats)
    d=mtf(physical2(y,job.I),256)
    z['at256']=d
    print('snell',dst,z['slack'],z['cos_min'],d['score'][0],z['T_min'],flush=True)
    save(dst,y[:33],job.I,13,*y[33:],joint=True,contact_after_element=3,contacts=[3,7],gap=job.gap,
         margin=z['slack'],predicted=val(r))
    np.savez('models/'+dst+'.npz',src=dst,Y=y[None],I=job.I)
    Path('runs/'+dst+'_margin.json').write_text(json.dumps(z,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

