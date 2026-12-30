"""A family of identical optical embeddings of a cemented parent.

At t=0 a temporary shell has exactly the index of the glass from which
it has been cut, so the artificial interface is invisible at all three
wavelengths. At t=1 the temporary shell becomes air. Only t=1 may be
retained for comparison. Auxiliary obstacles are final-design penalties.
"""
import d5_allstop as ext
from d5_scale import *
from d5_stationary import ranks
def imbued(src):
    a='bool init(const double*z,const double*G,int s) {'
    if a not in src:a=a.replace('bool init','int init')
    assert src.count(a)==1
    b=src.replace(a,a.replace('int s)','int s,const double*embed)'))
    b=b.replace('l.init(z,G,slot)','l.init(z,G,slot,P)')
    here='N[i][1]=G[i];N[i][3]=G[3+i];'
    assert b.count(here)==1
    b=b.replace(here,here+'''
            N[i][2]=1.+embed[0]*(G[i]-1.)+embed[1]*(G[3+i]-1.);
            if(embed[0]==1.&&embed[1]==0.)N[i][2]=G[i];
            if(embed[1]==1.&&embed[0]==0.)N[i][2]=G[3+i];''')
    chief='P[3*j]*l.stop,P[3*j+1]*l.stop'
    assert b.count(chief)==1 and b.count('l.init(z,G,slot,P)')==1
    return b.replace(chief,'j?P[3*j]*l.stop:0.,j?P[3*j+1]*l.stop:0.')
@lru_cache(None)
def hostkernel():
    return use_with(kernel.__wrapped__,dict(scaled=imbued))()
@lru_cache(None)
def gpuembed():
    assert os.getenv('DEVICE_RMS')=='gpu'
    return use_with(ext.gpuall.__wrapped__,dict(allsource=imbued))()
def parms(side,stage):
    return (1.-stage,0.) if side==0 else (0.,1.-stage)
def point(x,i,s,side,t,n=5,m=10):
    fn=use_with(ref.trace,dict(kernel=hostkernel,nodes=ext.raynodes(*parms(side,t))))
    return fn(x,i,s,n,m)
def solve(x,i,s,side,t,n,m,k,mu=1.,damp=.03,limit=.88,eps=1.e-5,amin=.42,on_gpu=False):
    p,q=parms(side,t)
    return use_with(ext.fit,dict(lib=lambda _:hostkernel(),gpuall=gpuembed))(x,i,s,p,q,n,m,k,mu,damp,limit,eps,amin,on_gpu)
def split(z,side,g,c):
    # g is the shell centre thickness in mm; c is the invisible curvature in mm^-1.
    x=z.copy()
    assert abs(z[1]-z[2])<1.e-6 and abs(z[4])<1.e-8
    x[4]=g/10.
    x[3+2*side]-=g/10.
    x[1+side]=100.*c
    return x
def slot(s,side):
    return {5:0,6:2-side,8:3,15:10,16:11}[int(s)]
def bond(file='r2bondfit'):
    a=np.load('models/'+file+'.npz')
    x,i,s=a['z'],a['i'],a['s']
    assert x.shape[1]==9 and len(i)==len(x)==len(s)
    # In model.cpp the stored third curvature and gap are ignored for
    # cemented slots. Reconstruct exactly those two tied coordinates.
    ok=np.isin(s,[5,6,8,15,16])
    x=x.copy()
    x[ok,2]=x[ok,1];x[ok,4]=0.
    return np.ascontiguousarray(x[ok],float),i[ok],s[ok]
def test(tag='d5_immerse'):
    x,i,s=bond();print('parent slots',len(x),np.unique(s,return_counts=True),flush=True)
    assert len(x)>0
    # Endpoints use untouched air kernel as a countercheck. Interior
    # reference observations use different invisible cut curvatures.
    samples=[]
    for side in [0,1]:
        errs=[];kinds=[]
        for a,b,c in zip(x,i,s):
            place=slot(c,side)
            try:
                g=float(min(1.,a[3+2*side]))
                y=split(a,side,g,.01*a[1])
                r,w,z=point(y,b,place,side,0.)
                u=split(a,side,g*1.7,.0009)
                e,v,m=point(u,b,place,side,0.)
            except ArithmeticError:continue
            err=[np.linalg.norm(r-e),abs(z[9]-m[9]),abs(z[10]-m[10]),abs(z[21]-m[21])]
            errs.append(err);kinds.append(int(c))
        y=np.asarray(errs)
        info=dict(side=side,count=len(y),maxerr=y.max(axis=0).tolist(),slots=sorted(set(kinds)))
        print(info,flush=True);samples.append(info)
        assert max(info['maxerr'])<1.e-7
    x,i,s=load('d5_bestApex')
    a,g,u=ref.trace(x,i,s,16,32)
    eps=[]
    for side in [0,1]:
        c,h,v=point(x,i,s,side,1.,16,32)
        eps.append([np.max(abs(c-a)),np.max(abs(h-g)),np.max(abs(v-u))])
    assert np.max(eps)<1.e-10
    out=dict(parent='r2bondfit',parent_count=len(bond()[0]),cuts=samples,physical_air=eps)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])
