"""Test every distinct catalog pair over the R2 shape/focal-length domain.
All numerical lower bounds on score refer to the finite real-ray quadrature.
"""
from r2_extended import extend
extend()
from base import G,V,unique,load,names
from project import allpairs
from r3_stationary import exact,report,read
from fractions import Fraction as Q
from functools import lru_cache
import r2_path as iv
import numpy as np
from pathlib import Path
import json,hashlib,sys,time


def inputs(factor=1.):
    spec=read('runs/r2_certexact.json')
    center=exact(report(spec['at']))
    assert spec['at']=='r2edge'
    B=spec['frame']
    w=[Q(spec['radius'])*Q(factor)]*7+[Q(spec['delta_efl_mm'])*Q(factor)]
    half=[sum(abs(Q(u))*r for u,r in zip(row,w)) for row in B]
    chart=np.array([[iv.bracket(a-b).l,iv.bracket(a+b).h]for a,b in zip(center,half)])
    chart[7,1]=min(chart[7,1],101.)
    assert np.all(chart[:,0]<=chart[:,1]) and chart[0,0]>0 and chart[-1,0]>99.
    for k in range(8):
        assert Q(chart[k,0])<=center[k]-half[k]
        assert Q(chart[k,1])>=min(center[k]+half[k],Q(101)) if k==7 else Q(chart[k,1])>=center[k]+half[k]
    return chart


def pupil():
    # Read the exact post-normalization weights from the reference evaluator
    # environment. Different NumPy builds can round leggauss weights differently.
    inputs=np.load('runs/r3_pupil.npz')
    meta=read('runs/r3_pupil.json')
    for key in ('nodes','angles','rim'):
        assert hashlib.sha256(inputs[key].tobytes()).hexdigest()==meta['sha256'][key]
    nodes=inputs['nodes']
    px,py,q=nodes.T
    x,y=iv.box(px.reshape(-1,64)),iv.box(py.reshape(-1,64))
    r=(x.square()+y.square()).root()
    ux=x/r;uy=y/r
    dot=ux[:,:32]*ux[:,32:]+uy[:,:32]*uy[:,32:]
    assert np.max(dot.h)<-.99999 and np.all(q.reshape(-1,64)==q[::64,None])
    # For opposite azimuths e,e', |e u-e' v|^2 >= 2*(1-e.e')*min|u|^2
    # when both signed heights lie in one interval avoiding zero.
    coef=iv.box(q[::64])*32.*(1.-np.max(dot.h,axis=1))
    R=6.25*r
    rad=np.column_stack((np.min(R.l,axis=1),np.max(R.h,axis=1),coef.l))
    ang=np.array([[p.pair() for p in iv.sine_cosine(a)]for a in [0.,1.5,3.]])
    assert np.array_equal(ang,inputs['angles'])
    return nodes,rad,ang


def catalog():
    assert np.all(np.isfinite(G[unique])) and np.all(G[unique]>1.)
    assert len(unique)==len(np.unique(G[unique],axis=0))==1501
    def abbe(k):
        F,d,C=map(Q,G[k])
        assert F>d>C
        return (d-1)/(F-C)
    order=[abbe(k)for k in unique[np.argsort(V[unique])]]
    assert all(b>a for a,b in zip(order,order[1:]))
    P=allpairs().astype(np.int32)
    assert len(P)*2==len(unique)*(len(unique)-1)
    assert np.all(V[P[:,0]]<V[P[:,1]])
    code=P[:,0].astype(np.int64)*len(G)+P[:,1]
    assert len(np.unique(code))==len(P)
    return np.vstack((P,P[:,::-1]))


def run(tag,factor=1.,threshold=.00430065):
    import cupy as cp
    from duty import pace
    start=time.monotonic()
    print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],'chart',factor,'threshold',threshold)
    mod=cp.RawModule(code=Path('r3_box.cu').read_text(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    axis=mod.get_function('axis');field=mod.get_function('field')
    chart=inputs(factor)
    assert chart.flags.c_contiguous and chart.dtype==np.float64
    P=catalog()
    nodes,rad,ang=pupil()
    x,gg,p,node,ri,angles=map(cp.asarray,(chart,G,P,nodes,rad,ang))
    L=len(P)
    code=cp.empty(L,dtype=cp.int32);val=cp.empty(L)
    pace(cp)
    axis(((L+127)//128,),(128,),(x,gg,p,np.int32(L),ri,np.float64(threshold),code,val))
    codes=code.get()
    print('axis codes -1..5',np.bincount(codes+1,minlength=7),round(time.monotonic()-start,3))
    # Any failed enclosure is retained.
    idx=np.where(codes<=0)[0]
    result=[]
    for a in range(0,len(idx),2048):
        pace(cp)
        sl=idx[a:a+2048]
        b=cp.ascontiguousarray(p[sl])
        qq=cp.empty((len(sl),3,2))
        field((len(sl)*3,),(128,),(x,gg,b,np.int32(len(sl)),node,angles,qq))
        ans=qq.get()
        energy=iv.box(0.)
        for j in range(3):
            energy=energy+iv.box(ans[:,j,0])
        lower=(energy*2500./9.).l
        assert np.all(np.isfinite(lower))
        result.append(lower)
    lower=np.maximum(val.get()[idx],np.concatenate(result))
    assert np.all(lower>=-1.e-10)
    lower=np.maximum(lower,0.)
    keep=lower<=threshold
    order=np.argsort(lower[keep])
    q=P[idx[keep]][order]
    ref=G[load('r2edge')[1]]
    anchor=np.where((G[q]==ref).all(axis=(1,2)))[0]
    assert len(anchor)==1
    print('remaining',len(q),'anchor',anchor,'elapsed',round(time.monotonic()-start,3))
    for pair,value in zip(q[:5],lower[keep][order][:5]):
        print([names[j]for j in pair],value)
    hist={str(k):int((codes==k).sum())for k in range(-1,6)}
    hist['field']=int((~keep).sum())
    hist['retained']=len(q)
    assert sum(hist[k]for k in ['1','2','3','4','5','field','retained'])==L
    doc=dict(catalog_count=len(unique),pairs=L,ordered_pair_sha256=hashlib.sha256(P.tobytes()).hexdigest(),
           shape_box=chart.tolist(),factor=factor,threshold=threshold,histogram=hist,
           reference_key='r2edge',reference_index=int(anchor[0]),radii_and_weight_minima=rad.tolist(),
           max_field_disagreement=float(np.max(np.abs(angles[:,:,1]-angles[:,:,0]))),
           number_energy_proofs=int((codes==5).sum()+(~keep).sum()),
           device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')
    np.savez_compressed('runs/'+tag+'.npz',i=q,low=lower[keep][order],
                        codes=codes.astype(np.int8),field_idx=idx,field_bound=lower,axis_bound=val.get()[codes==5])


if __name__=='__main__':run(sys.argv[1],*map(float,sys.argv[2:]))

