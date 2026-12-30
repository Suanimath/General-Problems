"""Exact action differences on aimed F, d, C paths and the frozen material
nomination model. Only physically encoded optical records are scored elsewhere.
"""
import argparse,time
from pathlib import Path
from functools import lru_cache
from w6gpu import cp,lens,upload,getstate,pulse,FLAGS,save,ident
from o6disp import launch,values

@lru_cache(None)
def module():
    nodes=Path('../o6disp_diag.cuh').read_text()
    nodes=nodes[nodes.index('extern "C" __global__ void xNodes'):]
    src='\n'.join((Path('w6ray.cuh').read_text(),Path('../o6disp.cuh').read_text(),
                   Path('w6eik.cuh').read_text(),nodes))
    return cp.RawModule(code=src,options=FLAGS+('--Ofast-compile=mid',))
def action(state,nr,na,offset,chunk=12288):
    m=module()
    L=upload(lens(state))
    if len(L)!=86 or state.get('air34') or state.get('stop_surface',5)!=5:raise ValueError('use the cemented stop reference only')
    s=cp.empty(128);ref=cp.empty((12,80));bad=cp.zeros(1,cp.int32)
    n=nr*na
    xy=cp.empty((n,3))
    launch(m,'xNodes',(n+127)//128,128,nr,na,offset,xy)
    launch(m,'weInit',1,32,L,s,ref,bad)
    if bad.item():raise ValueError('chief')
    pulse()
    rows=cp.empty((4,3,n,54))
    for i in range(0,12*n,chunk):
        q=min(chunk,12*n-i)
        launch(m,'weTerms',(q+63)//64,64,L,s,ref,xy,i,q,n,rows,bad)
        pulse()
    if bad.item():raise ValueError(('eikonal',bad.item()))
    return rows,xy
def moments(X,Y,W):
    # Last two axes are pupil and feature.
    return cp.sum((X*W[...,None] if W.ndim>1 else X*W[:,None])[...,None]*Y[...,None,:],axis=-3)
def stats(state,nr,na,offset):
    r,p=action(state,nr,na,offset)
    w=p[:,2]/cp.sum(p[:,2])
    def rms(y):return cp.sqrt(cp.sum(y*y*w,axis=2))
    def avg(y):return cp.sum(y*w,axis=2,keepdims=True)
    phi=r[:,:,:,0];length=r[:,:,:,13:21]
    extra=r[:,:,:,1:6]
    a=r[:,:,:,6];b=r[:,:,:,7]
    err=cp.stack([cp.max(cp.abs(r[:,:,:,j])) for j in (8,9,53)]+
       [cp.max(cp.abs(a-cp.sum(r[:,:,:,29:37],axis=3))),cp.max(cp.abs(b-cp.sum(r[:,:,:,37:45],axis=3))),
        cp.max(cp.abs(phi[:,0]-phi[:,1]-phi[:,2]))])
    if not (cp.all(cp.isfinite(r))&(cp.max(err)<3.e-10)).item():raise ArithmeticError(values(err))
    pulse()
    # Remove piston. Fit and display the contribution in the spectral-difference
    # direction, leaving the remaining components in the inverse model.
    h=phi-avg(phi)
    parts=cp.concatenate((length,extra),axis=-1)
    proj=cp.sum(parts*h[:,:,:,None]*w[:,None],axis=2)/rms(h)[:,:,None]
    el=cp.sum(length,axis=3)
    f=r[:,:,:,21:29]
    feat=cp.concatenate((phi[:,:,:,None],f),axis=3)*1000.
    center=feat-cp.sum(feat*w[:,None],axis=2,keepdims=True)
    gram=moments(center,center,w)
    # How sensitive is the normalized pupil to each element's absorption?
    # Compare the average in the outer part of the pupil to the full average.
    rim=w*(cp.sum(p[:,:2]*p[:,:2],axis=1)>.81)
    rim/=cp.sum(rim)
    log_parts=cp.stack((r[:,1,:,29:37],r[:,2,:,29:37],r[:,0,:,37:45]),axis=1)
    edge=cp.sum(log_parts*(rim-w)[:,None],axis=2)
    slope=cp.sum(f*(rim-w)[:,None],axis=2)
    out=dict(glass=state.get('glass'),aim_iterations=values(cp.sum(r[:,:,:,10])),
      errors=values(err),rms_delta_opd_nm=values(1.e6*rms(h)),
      rms_opd=values(1.e6*rms(r[:,:,:,11]-avg(r[:,:,:,11]))),
      mean_path_error_nm=values(1.e6*rms(phi-el-avg(phi-el))),
      projection_nm=values(1.e6*proj),closure_nm=values(1.e6*(cp.sum(proj,axis=2)-rms(h))),
      log_amp_outer=values(edge),log_amp_total=values(cp.sum(edge,axis=2)),slope=values(slope),gram=values(gram))
    pulse(force=True)
    return out
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    doc=dict(params=vars(a),official=False,device=ident(),experiments=[],
      axes='fields 0 10 20 30 deg; pairs FC Fd dC; log amplitude F d C',
      errors='raw action mm, optical depth, referenced action mm, A and B log amplitudes, FC-Fd-dC mm',
      projection='signed nm: E1..E8, segment, cap, chief-shift, end direction, reference sphere',
      gram='mum^2, centered OPD difference and E1..E8 mean lengths relative to chief scaled by nd-1',
      slope='mm, outer 19 percent area minus full mean of the same lengths')
    t=time.monotonic()
    for label in a.sources:
        state=getstate(label)
        for nr,na,o in [(8,32,0.),(16,64,.373)] if a.check else [(16,64,.373)]:
            s=stats(state,nr,na,o)
            print('action',label,nr,s['errors'],s['rms_delta_opd_nm'][-1],s['mean_path_error_nm'][-1],flush=True)
            doc['experiments'].append(dict(source=label,grid=[nr,na,o],**s))
            doc['elapsed']=time.monotonic()-t
            save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sources',nargs='+',default=['KWp3','Ch8','s4ash'])
    p.add_argument('--check',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    main(a)
