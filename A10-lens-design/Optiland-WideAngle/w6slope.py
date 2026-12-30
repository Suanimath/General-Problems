"""Differential pupil slopes and a finite-shift boundary model. GPU only."""
from pathlib import Path
import argparse,time
from w6gpu import cp,NC,NV,NZ,NY,FLAGS,QKEYS,ident,pulse,get,getstate,save,unpack
from w6opt import Solver

def generate(air=False):
    ray=Path('w6ray.cuh').read_text()
    ev=Path('w6eval.cuh').read_text()
    # Reuse the exact propagator, retaining pupil tangents after aiming.
    s=ray[ray.index('DEV bool shoot'):ray.index('DEV void maxpos')]
    s=s.replace('bool shoot','bool sShoot').replace('Hit &hit','SlopePoint &sp')
    s=s.replace('double hx=1','double us=0.,ut=0.,vs=0.,vt=0.,Za=0.,Zb=0.;\n    double hx=1')
    s=s.replace('if(p<=last){','{')
    s=s.replace('hx-=i*l;',r'''
#ifdef W6_AIR
        if(p&1){
#else
        if((p&1)||p==6){
#endif
            double b=.5*L.al[3*((p-1)>>1)+w];
            Za+=b*l;Zb+=b*m2;
        }
        hx-=i*l;''')
    s=s.replace('double sx=dx-x,sy=dy-y;',r'''
          double detp=hx*by-bx*hy;
          if(!(fabs(detp)>1.e-11))return false;
          us=a[32]*by/detp;ut=-a[32]*hy/detp;
          vs=-a[32]*bx/detp;vt=a[32]*hx/detp;
          double sx=dx-x,sy=dy-y;''')
    s=s.replace('hit={x+t*i,y+t*j,i,j,op+t,-.5*atten};',r'''
    hx+=t*ix;hy+=t*iy;hz+=t*iz;
    bx+=t*ux;by+=t*uy;bz+=t*uz;
    sp.X=Sg(us,ut,vs,vt,hx-i*hz/k,bx-i*bz/k);
    sp.Y=Sg(us,ut,vs,vt,hy-j*hz/k,by-j*bz/k);
    sp.U=Sg(us,ut,vs,vt,ix,ux);
    sp.V=Sg(us,ut,vs,vt,iy,uy);
    sp.Z=Sg(us,ut,vs,vt,Za,Zb);
    sp.hit={x+t*i,y+t*j,i,j,op+t,-.5*atten};''').replace('isfinite(hit.s)','isfinite(sp.hit.s)')
    if 'sp.U=' not in s or 'us=a[32]' not in s:raise ValueError('propagation text')
    header=ev[ev.index('constexpr int ND'):ev.index('KERNEL void launch')]
    header=header[:header.index('constexpr int Ntrace')]+header[header.index('struct Env'):]
    fan=Path('w6slope.cuh').read_text().replace('// SLOPE_SHOOT',s)
    return '\n'.join(('#define W6_AIR' if air else '',ray,header,
            ev[ev.index('KERNEL void geom'):ev.index('// Frequency-')],fan,
            Path('w6solve.cuh').read_text()))
class Slope(Solver):
    def __init__(self,air=False,adapt=None):
        self.nz=31 if air else NZ
        self.ns=2*self.nz+1
        self.nr=31*8
        self.env_size=51
        code=generate(air)
        self.mod=cp.RawModule(code=adapt(code) if adapt else code,options=FLAGS+('--Ofast-compile=mid',))
        self.func={}
        self.K=self.call
    def evaluate(self,states,calibrate=False):
        b=len(states)
        K=self.K
        env=cp.zeros((b,self.env_size))
        pts=cp.empty((b,192,16))
        mono=cp.empty((b,24,3))
        c=cp.empty((b,NC))
        q=cp.empty((b,NY))
        residual=cp.empty((b,self.nr))
        K('fan',(b,),256,states,env,pts)
        if calibrate:
            diag=cp.zeros((b,12));bad=cp.zeros(b,cp.int32)
            K('sCal',(b,),192,states,pts,diag,bad)
        K('sMono',(b,),32,states,pts,mono,env)
        K('sPoly',(b,),256,states,pts,mono,residual,q,env)
        K('geom',(b,),1,states,env,c,q)
        K('sEnd',(b,),1,mono,residual,q)
        if calibrate:
            pulse()
            self.check=dict(slopes=diag.get().tolist(),bad=bad.get().tolist(),per_color=mono.get().tolist(),
                            order='max_error_then_max_value_ux_uy_x_y_logA_wave_mm')
            ok=cp.all(diag[:,:6]<cp.asarray([2.e-6,2.e-6,3.e-5,3.e-5,2.e-6,2.e-7]))
            if not (ok & cp.all(bad==0)).item():
                print('checks failed',self.check['slopes'],self.check['bad'])
                raise RuntimeError('pupil derivative')
        return residual,c,q
    def mode(self,m):
        self.K('modeSlope',(1,),1,m)
def summaries(q):
    return [dict(zip(QKEYS,row)) for row in q.get().tolist()]
def calibrate(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    t=time.monotonic()
    e=Slope()
    src=[getstate(k) for k in a.inputs]
    states,z=e.init(src)
    r,c,q=e.evaluate(states,True)
    pulse()
    d=dict(official=False,device=ident(),params=vars(a),derivatives=e.check,initial=summaries(q))
    print('slopes',e.check['slopes'],e.check['bad'],flush=True)
    print('values',d['initial'],flush=True)
    if not cp.all(q[:,11]==0).item():raise ValueError('invalid')
    baseline=Solver()
    def reference(s):
        rq,_,q=baseline.evaluate(s)
        pulse()
        return summaries(q)
    d['proxy']=reference(states)
    d['checks']=[]
    for mode in a.mode:
        s=states.copy()
        ta=time.monotonic()
        e.mode(mode)
        best,bq,h=e.epoch(s,a.steps,.4,2.e-7,1.e-12)
        pulse()
        tmp=dict(mode=mode,steps=a.steps,time=time.monotonic()-ta,
                 summary=summaries(bq),end=s.get().tolist(),trace=h.get().tolist())
        tmp['proxy']=reference(s)
        d['checks'].append(tmp)
        print('compared',mode,tmp['time'],[(x['proxy'],x['slack']) for x in tmp['proxy']],flush=True)
    d['wall']=time.monotonic()-t
    save(a.out,d)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--inputs',nargs='+',default=['KWp3','KTp2','s4ash','vH7'])
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--mode',type=int,nargs='+',choices=(0,1,2),default=[0,1,2])
    calibrate(p.parse_args())
