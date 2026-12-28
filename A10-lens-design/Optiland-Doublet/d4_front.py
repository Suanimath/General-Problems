"""Front stop comparison, with exact common-sensor projection.

Each arm has the same evaluation schedule and regularized GN solve.
Shortlisted outputs must be rebuilt and independently checked by the
unmodified evaluator, even if the custom aim and ray tests pass here.
"""
from d4_projection import *
from base import measure,evalcpu,save
import hashlib
from scipy.optimize import least_squares

def parameters(z,L,df):
    return np.r_[z[:6],df*10.,.5,z[6]]
def geometry(z,L):
    return residual(z,L,8,24)
def initial(z,L,d):
    return residual(z,L,8,24,d)
def score_at(z,L,n,m):
    r,Y,c,df,a,g=residual(z,L,n,m,extra=True)
    return r@r,df,a,g
def solve(z0,L):
    z=z0.copy()
    log=[];prev=[]
    t=time.process_time()
    for n,m,count in [(6,16,8),(10,28,6),(16,64,3)]:
        lm=1.e-10
        best=1.e20
        for j in range(count):
            r=residual(z,L,n,m)
            D=np.array([residual(z+w*1.e-21j,L,n,m).imag*1.e21 for w in np.eye(len(z))[:6]]).T
            Q=D.T@D
            g=D.T@r
            step=np.linalg.solve(Q+np.diag(lm*np.diag(Q)),-g)
            old=float(r@r)
            u=z.copy();u[:6]+=step
            y=residual(u,L,n,m)
            if y@y<old+2.e-15 and np.linalg.norm(step)<.03:
                lm=max(lm*.1,1.e-16);z=u
            else:lm*=10.
            prev.append(dict(n=n,m=m,score=old,max_g=float(np.max(abs(g))),step=float(np.linalg.norm(step))))
    q,df,rad,dist=score_at(z,L,16,64)
    dense=score_at(z,L,32,128)[0]
    return z,df,dict(score=q,dense=dense,defocus=df,max_height=rad,min_z=dist,trace=prev,cpu_s=time.process_time()-t)
def benchmark(src='r3limit',tag='d4plane'):
    z0,L,df,i=setup(src)
    out={}
    for mode in [10,0]:
        z=z0.copy();z[-1]=int(mode==0)
        z,df,rec=solve(z,L)
        x=parameters(z,L,df)
        u,h,a=measure(x,i,mode,5,0.)
        assert abs((u/20.)**2-rec['score'])<2.e-12 and h<=1.e-10

        label=tag+str(mode)
        assert not Path('models/'+label+'.json').exists()
        save(label,x,i,mode,5,0.)
        print('retuned',mode,rec['score'],rec['dense'],rec['trace'][-1],h,flush=True)
        out[str(mode)]=rec
    out['source']=src;out['count']=dict(residual=34,complex_derivatives=102,orders=[[6,16,8],[10,28,6],[16,64,3]])
    Path('runs/'+tag+'_front.json').write_text(json.dumps(out,indent=1)+'\n')
def evaluate(name):
    from verify import export
    from audit import audit
    export(name)
    report=json.loads(Path('models/'+name+'.report.json').read_text())
    print(name,report['eligible'],report.get('score'),report['violations'],flush=True)
    if report['eligible']:audit(name)

def seed(key='r3limit',tag='d4expand'):
    z,L,df,i=setup(key)
    z[:7]=[-.5,4.2,4.5,3.,.4,2.5,1.-1.e-6]
    z[-1]=1.
    A,K,c4,B=para(z,L)
    raw=-1./(K-(1.-L[1,1])*(-.014060)*A)
    print('A',A,'C',K,'raw EFL',raw,'c4',c4,'BFL',B,flush=True)
    q=score_at(z,L,16,64)
    store={}
    for mode in (0,1,2,3,4,10,11):
        x=parameters(z,L,q[1]);x[7]=.5
        y,a=evalcpu(x,i,mode,5,0.)
        r,v,a=measure(x,i,mode,5,0.)
        # Signed sag of a real surface at the stop rim is a feasibility
        # check even when the point at the axis happens to be tangent.
        feasible=bool(v<0. and not(mode==10 and z[0]<0))
        record=dict(slot=mode,variables=x.tolist(),state=a.tolist(),merit=(r/20.)**2,largest=v,
            slack_negative=y[-17:].tolist(),valid_native=feasible)
        print('seed',mode,record['merit'],v,feasible,flush=True)
        store[str(mode)]=record
    info=dict(arms=store,front_z=float(sag(-.005,6.25**2)),parameterized_score=float(q[0]),A=A,C=K,defocus=q[1],raw_efl=raw,
        BFL=B,c4=c4)
    Path('runs/'+tag+'_seed.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

