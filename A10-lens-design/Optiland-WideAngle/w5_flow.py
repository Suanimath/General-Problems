"""Continue the lens with a tangent that initially preserves the wavefront.
Physical anchoring coordinates. No intermediate spectrum may be exported.
"""
from w5_course import *
from x4contact import joint
from optical import mtf
from model import physical
import contextlib
META={'g':'MISC:Rubin-grey','s':'SCHOTT:SF6G05','f':'SUMITA:K-PSFn1','k':'SUMITA:K-PSFn2','p':'SCHOTT:P-SF67'}
def datum(code,ref,tag):
    old=Path('runs/'+tag+'.json')
    if old.exists():
        q=json.loads(old.read_bytes())
        assert q['code']==code and q['ref']==ref
        return q
def goal(code,I):
    res=I.copy()
    if code!='-':
        for d,m in zip(code[::2],code[1::2]):
            j=int(d)-1
            assert 0<=j<8 and j!=2
            res[j]=names.index(META[m])
    return res
def route(M,name,rate=.10,charge=5,lm=5.e-6,control=0,keep=()):
    y=M.y0.copy();z=M.evaluate(y);assert z is not None
    stages=[(0.,y,z[4],min(z[2]),M.calls)]
    h=rate;r=0.;fees=0;failure=0;trail=[]
    while r<1.-1.e-8 and M.calls<M.limit-1:
        h=min(h,1.-r)
        # Horizontal lift of a spectral increment in the metric of
        # the real-wave residual Jacobian. No zero-length forcing drift.
        t=z if control==1 else (np.zeros_like(z[0]),*z[1:])
        buffer=min(.004,h*h*(.18 if failure<2 else .55))
        v,mu,size,L,gmin,K=M.step(t,h*M.path,lm,.80,buffer)
        y1=y+v;trial=M.evaluate(y1)
        if trial is None or (min(trial[2])<-.12 and h>.005) or size>1.15:
            failure+=1
            h*=.52
            if h<.0002:break
            continue
        if size<1.e-10 and np.max(abs(h*M.path))<1.e-8 and r+h<1.-1.e-8:
            h=1.-r
            continue
        r=min(1.,r+h)
        until=M.limit if r>=1.-1.e-9 else min(M.calls+charge,int(M.limit*.95))
        y,z=M.adjust(y1,trial,until,lm=min(.00025,max(lm,L*.45)),cap=.4)
        stages.append((r,y,z[4],min(z[2]),M.calls));trail.append([min(trial[2]),trial[4],size,buffer])
        if len(stages)<=3 or r>=1 or len(stages)%6==0:
            print(name,round(r,5),round(z[4],9),round(min(z[2]),8),M.calls,M.rejected,flush=True)
        if z[4]>.012 or min(z[2])<-.12:break
        h=min(rate,h*1.45 if min(z[2])>-.005 else h*1.03);failure=0
    if not np.any(M.path):
        y,z=M.adjust(y,z,M.limit,lm=lm)
        stages.append((1.,y,z[4],min(z[2]),M.calls))
    return y,z,stages,trail
def export(y,I):
    x,j=decode(y)
    assert max(abs(x[35:59]-coords[I].ravel()))<1.e-9 and max(abs(x[59:83]-alpha[I].ravel()))<1.e-9
    from model import transfer
    z=transfer(x[:33],np.full((8,3),1.65),G[I])
    return merge(np.r_[z,x[33:35]])


def run(ref,tag,code,free='-',limit='135',rate='.125',charge='6',lm='.000003',n='4',m='6',disk='0',control='0'):
    tic=time.monotonic();cpu=time.process_time();hist=w5_stats.read()
    if datum(code,ref,tag):return
    M=Model(ref,pairs(code),pairs(free),int(limit),n=int(n),m=int(m),disk=int(disk))
    G1=goal(code,M.I);M.goal=G1;M.path=spec(M.y0,G1)-M.y0
    M.path[np.abs(M.path)<1.e-12]=0.
    y,z,states,trail=route(M,tag,float(rate),int(charge),float(lm),int(control))
    r=states[-1][0];physical_glass=r>=1.-1.e-8 and not len(M.free)
    result=dict(tag=tag,ref=ref,code=code,free=free,nm=M.res,limit=int(limit),rate=float(rate),charge=int(charge),
        lm=float(lm),control=int(control),source_materials=[names[i]for i in M.I],sink_materials=[names[i]for i in G1],
        fraction=float(r),physical_glass=physical_glass,merit=float(z[4]),slack=float(min(z[2])),
        stages=[[float(t),float(f),float(g),k] for t,y1,f,g,k in states],predictor=trail,trace=M.record,
        stats=stat(tic,cpu,hist,M))
    np.savez('models/'+tag+'.npz',source=ref,x=y,v=decode(y)[0],path=np.stack([x[1] for x in states]),I=M.I,goal=M.goal,free=M.free,slots=M.slots)
    if physical_glass and min(z[2])>-.0001:
        ty=export(y,G1)
        try:
            q=mtf(joint(ty,G1),256);result['mtf_proxy']=q['score'][0];result['T']=float(np.min(q['absorption_only_transmission']))
        except (ArithmeticError,ValueError,AssertionError) as e:result['replay_rejected']=str(e)
    result['overall']=dict(wall_s=time.monotonic()-tic,cpu_s=time.process_time()-cpu)
    Path('runs/'+tag+'.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    print('flow',tag,code,free,r,z[4],min(z[2]),result.get('mtf_proxy'),M.calls,M.rejected,result['overall'],flush=True)
if __name__=='__main__':
    print(w5_stats.install(),flush=True)
    for a in sys.argv[1:]:run(*a.split(','))

