"""Restore the shared-radius condition before replacing a microscopic E5/E6 air gap.

At fixed n5,n6 and total track, the d-line transfer fixes all three
cemented curvatures as functions of t5. The near-coincident air pair from
w5_carry[4] is the uncemented control. The solver optimizes all free
geometry at fixed catalogue and focal-length/f-number constraints.
"""
from w5rest_chart import Anchor,NAMES,INDEX,N,ROOT,read,put,multiply
from w5rest_factor import matrix
from w5rest_trace import normalized,physical_config,Kernel
from w5rest_audit import controls
from w5rest_solver import Task,Budget,Timeout
from w5rest_bench import Candidate,stage
from optical import para
import hashlib,sys,os
from time import process_time,monotonic
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def carry():
    row=read(ROOT/'s4ash_carry.json')
    z=Anchor('s4ash')
    z.ids[4:7]=[INDEX[k] for k in row['keys']]
    z.a=np.array(row['phys'])
    assert z.a.shape==(37,) and abs(z.a[9]-z.a[10])<1.e-8
    return z

def start(source,mode,t=2.04):
    b=source.pair(5)
    a=source.a.copy()
    if mode=='air':c=(3,)
    elif mode=='merge':
        c=3,5
        a[10]=a[9]
        a[25]=0.
    elif mode=='inverse':
        c=3,5
        a[b.sl]=b.contact(b.n0,b.m0,t)
    else:raise ValueError(mode)
    d=multiply(a[b.sl],b.n0,b.m0)
    error=float(abs(d-b.M).max())
    if mode!='merge':assert error<1.e-12
    spec=dict(arm=mode,matrix_error=error,total_delta=float(a[b.sl[4:]].sum()-b.T),
              pair=a[b.sl].tolist(),control_hash=sha(ROOT/'s4ash_carry.json'))
    return Candidate(normalized(a,source.ids,source),source.ids,c,spec,[])

def sample(K,c,n=72):
    s,j,R=physical_config(c.x,c.I,c.c)
    assert j==5
    efl=para(s,j)[0]
    levels,weights=np.polynomial.legendre.leggauss(3)
    p=(np.outer(np.sqrt((levels+1.)/2.),np.exp(2j*np.pi*np.arange(12)/12.))).ravel()
    rim=np.exp(2j*np.pi*np.arange(n)/n)
    p=np.r_[0.+0.j,rim,p]
    P=np.column_stack([p.real,p.imag])
    z=np.zeros(len(s))
    y=np.array([[K.beam(s,j,R,f,w,P,z) for w in range(3)] for f in [0.,10.,20.,30.]])
    h=np.sqrt(z)
    measure,mech=controls(s,j,R,h)
    D=y[1:,1,0,1]/(efl*np.tan(np.deg2rad([10.,20.,30.])))-1.
    X=y[:,:,1+n:,:2]
    W=np.repeat(weights/(2.*12.*3.),12)
    center=(X*W[None,None,:,None]).sum((1,2))
    spot=np.sqrt((np.square(X-center[:,None,None,:]).sum(-1)*W).sum((1,2)))
    glass=np.flatnonzero(s[:,3]!=1.)
    r=mech[glass]
    sag=lambda k:k*r*r/(1.+np.sqrt(1.-(r*k)**2))
    edges=s[glass,1]+sag(s[glass+1,0])-sag(s[glass,0])
    return dict(**measure,dist=D.tolist(),R5=float(r[4]),R6=float(r[5]),edges=edges.tolist(),
              rays=y.shape[0]*y.shape[1]*y.shape[2],rms_um=(spot*1000.).tolist(),
              total_rms_um=float(np.sqrt(np.mean(spot**2))*1000.),aim=float(y[...,7].max()),
              clear=h.tolist())
def validate():
    z=carry();K=Kernel()
    st=process_time();tests=[]
    for mode in ('air','merge','inverse'):
        q=start(z,mode)
        obs=sample(K,q)
        tests.append(dict(q.metadata,**obs))
        print(mode,'edge5',obs['edges'][4],'r5',obs['R5'],'rms',obs['total_rms_um'],'dist',obs['dist'],flush=True)
    assert tests[1]['edges'][4]<0. and tests[2]['edges'][4]>1.
    put(ROOT/'s4ash_carry_check.json',dict(tests=tests,seconds=process_time()-st,rays=K.drain()))
def run(tag='check',seconds='15',modes='inverse,air'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15 and tag.isidentifier()
    if tag=='check':return validate()
    root=ROOT/tag;root.mkdir(exist_ok=True)
    files=[Path(n) for n in ('w5rest_carry.py','w5rest_solver.py','w5rest_bench.py','w5rest_chart.py',
           'w5rest_trace.py','w5rest_audit.py','s4_lagrange.py','optimize.py','wave.cpp','rays.cpp',
           'glass.json','excluded.json','runs/bulk_power.json')]+[ROOT/'s4ash_carry.json']
    plan=dict(methods=modes,seconds=float(seconds),inputs={str(f):sha(f)for f in files},
              device='CPU20',nice=os.nice(0),precision='float64')
    ref=root/'plan.json'
    if ref.exists():assert plan==read(ref)
    else:put(ref,plan)
    for mode in modes.split(','):
        path=root/(mode+'.json')
        if path.exists():
            assert read(path)['revision']==sha(ref);continue
        K=Kernel();w=Budget(float(seconds))
        origin=carry()
        q=start(origin,mode)
        q.metadata['initial']=sample(K,q,32)
        log=[]
        print('begin',mode,q.metadata['initial']['edges'][4],q.metadata['initial']['total_rms_um'],flush=True)
        schedule=[(.12,(True,4,5,0,90,3.e-6)),
                  (.245,(True,4,5,0,140,1.e-7)),
                  (.365,(True,4,5,0,100,3.e-8)),
                  (.565,(False,4,5,0,115,1.e-5)),
                  (.71,(False,5,6,0,82,1.e-6)),
                  (.865,(False,6,8,256,40,1.e-6)),
                  (.975,(False,8,10,256,25,5.e-7))]
        selected=None
        for cap,spec in schedule:
            w.settime(cap)
            try:
                w.check()
                z=stage(K,w,q,spec,step=.5 if spec[1]<6 else .25)
            except Timeout:continue
            if z is None:
                if spec[0]:break
                continue
            q=z;note=q.stages[-1]
            if not spec[0]:selected=q
            log.append(dict(x=q.x.tolist(),**note))
            print(mode,'step',spec,note,flush=True)
        result=dict(method=mode,source='s4ash_carry[4]',revision=sha(ref),cap=float(seconds),
              stats=w.stats,cpu=w.elapsed(),wall=monotonic()-w.wall,rays=K.drain(),log=log,
              selected=selected.record() if selected else None,initial=q.metadata)
        result['over_cap']=result['cpu']>float(seconds)
        put(path,result)
if __name__=='__main__':run(*sys.argv[1:])
