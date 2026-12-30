"""Finite-aperture spectral differences and direct simultaneous refractor contributions.
All tracing, off-axis derivative transport, projection and checks execute on CUDA.
"""
from pathlib import Path
import argparse,json,time
from o6host import cp,pulse,ident
HOME=Path(__file__).resolve().parent
EXAMPLES={'r':'Optiland-RMS/round3/models/f4n5.report.json',
 'd':'Optiland-Doublet/models/d5_bestApex.report.json',
 'p':'Optiland-Doublet/models/d5_bphUpper.report.json',
 'w':'Optiland-WideAngle/runs/w6margin2.best.json'}
ANGLES={6:[0.,7.,10.,12.,14.],2:[0.,1.5,3.],8:[0.,10.,20.,30.]}
def load(name):
    # Read physical output arrays from R6 studies with stop at slot 5.
    if '.json:r' in name:
        key,number=name.rsplit(':r',1)
        q=json.loads(Path(key).read_bytes())
        j=int(number)
        a=q['geometry'][j]
        if len(a)!=60 or q['source']!='models/f4n5.report.json':raise ValueError('unknown lens layout')
        ids=[q['catalog']['order'][int(k)] for k in q['chosen'][j][42:48]]
        ns=[a[i:i+3] for i in range(24,42,3)]
        surf=[[a[i],a[12+i],i//2 if i%2==0 else -1] for i in range(12)]
        return surf,ids,ns,1,5,a[54],q['audit'][j][1]['score']
    path=HOME/EXAMPLES[name] if name in EXAMPLES else Path(name)
    q=json.loads(path.read_bytes())
    if 'prescription' in q:
        f=q['prescription']
        g=q['geometry']['elements']
        ids=[u['material']['catalog']+':'+u['material']['name'] for u in g]
        ns=[u['refractive_indices_FdC'] for u in g]
        labels={u['front_surface']:k for k,u in enumerate(g)}
        surf=[[0. if u['radius_mm'] is None else u['radius_mm'],u['thickness_after_mm'],labels.get(i,-1)] for i,u in enumerate(f['surfaces'])]
        return surf,ids,ns,0,f['stop_surface'],f['stop_radius_mm'],q['score']
    if 'phys' in q and len(q['phys'])==37:
        # W6 in-memory record. Slots 5 and 6 represent a single cemented surface.
        a=q['phys']
        if a[5]!=a[6] or a[21]!=0.:raise ValueError('geometry')
        surf=[[a[i],a[16+i],i//2 if i%2==0 else -1] for i in range(16) if i!=5]
        return surf,q['glass'],q['ns'],1,5,a[32],None
    raise ValueError(name)
def save(file,doc):
    f=Path(file);tmp=f.with_suffix('.partial')
    tmp.write_text(json.dumps(doc,allow_nan=False,indent=1)+'\n');tmp.replace(f)
def module():
    src='\n'.join((HOME/p).read_text() for p in ('o6disp.cuh','o6disp_diag.cuh'))
    return cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true','--Ofast-compile=mid'))
def launch(mod,key,blocks,threads,*args):
    mod.get_function(key)((blocks,),(threads,),tuple(cp.int32(x) if type(x)==int else cp.float64(x) if type(x)==float else x for x in args))
def values(x):
    return x.get().tolist()
def projection(Y,weight,dn,stats):
    # Y[field,pupil,endpoint_or_glass,x/y/sx/sy], dn[glass]
    W=weight[None,:,None,None]
    mean=cp.sum(Y*W,axis=1,keepdims=True)
    T=Y-mean
    D=T[...,:2];U=T[...,2:]
    B=cp.sum(W*D[:,:,:2]*U[:,:,:2],axis=1)
    A=cp.sum(W*U[:,:,:2]**2,axis=1)
    Z=-B/A
    def avg(a):return .5*(a[:,:,0:1]+a[:,:,1:2])
    da=cp.sum(W*2.*avg(U)*U[:,:,2:],axis=1)
    db=cp.sum(W*(avg(D)*U[:,:,2:]+avg(U)*D[:,:,2:]),axis=1)
    dz=-(db+cp.mean(Z,axis=1,keepdims=True)*da)/cp.mean(A,axis=1,keepdims=True)
    span=Z[:,:,0]-Z[:,:,1]
    split=(dz[:,:,0]-dz[:,:,1])*dn[None,:]
    dMu=mean[:,0,2:,1]*dn[None,:]
    MC=mean[:,0,:2,1]
    diff=span[:,0]-span[:,1]
    # Independently decompose the square energy across colours using
    # a pupil scalar product, without assigning a separate best sensor.
    diffXY=Y[:,:,0,:2]-Y[:,:,1,:2]
    difM=cp.sum(diffXY*weight[None,:,None],axis=1,keepdims=True)
    energy=cp.sum(diffXY*diffXY*weight[None,:,None],axis=(1,2))
    parts=cp.sum(W*diffXY[:,:,None,:]*Y[:,:,2:,:2],axis=(1,3))*dn[None,:]
    d=diffXY-difM
    central=cp.sum(d*d*weight[None,:,None],axis=(1,2))
    centered=cp.sum(W*d[:,:,None,:]*D[:,:,2:],axis=(1,3))*dn[None,:]
    errors=cp.stack((cp.max(stats[:,:,0]),cp.max(stats[:,:,1]),
        cp.max(cp.abs(diff-cp.sum(split,axis=1))),cp.max(cp.abs(MC[:,0]-MC[:,1]-cp.sum(dMu,axis=1))),
        cp.max(cp.abs(energy-cp.sum(parts,axis=1))),cp.max(cp.abs(central-cp.sum(centered,axis=1)))))
    if not (cp.all(cp.isfinite(errors))&(cp.max(errors)<2.e-8)).item():raise ValueError(values(errors))
    pulse()
    return dict(max_error_mm_or_mm2=values(errors),min_abs_det=values(cp.min(cp.abs(stats[:,:,2]))),
        iterations=values(cp.sum(stats[:,:,3])),delta_n=values(dn),z_um=values(Z*1000.),
        astig_um=values(span*1000.),delta_astig_um=values(diff*1000.),glass_astig_um=values(split*1000.),
        delta_centroid_um=values((MC[:,0]-MC[:,1])*1000.),glass_centroid_um=values(dMu*1000.),
        raw_difference_um2=values(energy*1.e6),glass_raw_um2=values(parts*1.e6),
        centered_difference_um2=values(central*1.e6),glass_centered_um2=values(centered*1.e6))
def sample(mod,name,rings,spokes,offset,allpairs):
    surf,ids,ns,curv,stop,rad,score=load(name)
    G=len(ids);n=rings*spokes
    angles=ANGLES[G];F=len(angles)
    assert len(surf)<=16 and stop<len(surf) and G in (2,6,8)
    s=cp.empty(128);bad=cp.zeros(1,cp.int32)
    g=cp.asarray(ns,cp.float64);a=cp.asarray(angles,cp.float64)
    xy=cp.empty((n,3))
    launch(mod,'xLoad',1,1,cp.asarray(surf,cp.float64),g,len(surf),G,stop,curv,rad,s,bad)
    launch(mod,'xNodes',(n+127)//128,128,rings,spokes,offset,xy)
    if bad.item():raise RuntimeError('load')
    W=xy[:,2]/cp.sum(xy[:,2]);pulse()
    out=dict(source=name,glass=ids,angles=angles,grid=[rings,spokes,offset],historical_score=score,pairs={})
    Y=cp.empty((F,n,G+2,4));stats=cp.empty((F,n,4));end={}
    for p,q in ([(0,2),(0,1),(1,2)] if allpairs else [(0,2)]):
        for off in range(0,F*n,4096):
            launch(mod,'xRays',(min(F*n-off,4096)+63)//64,64,s,p,q,G,off,F,n,a,xy,Y,stats,bad)
            pulse()
        if bad.item():raise RuntimeError((name,'ray',bad.item()))
        k='FdC'[p]+'FdC'[q]
        r=projection(Y,W,g[:,p]-g[:,q],stats)
        gram=cp.empty((F,G,G))
        mod.get_function('xQuad')((G,G,F),(128,),(cp.int32(G),cp.int32(n),Y,xy,gram))
        gram*=1.e6/cp.sum(xy[:,2])
        dn=g[:,p]-g[:,q]
        K=gram*dn[None,:,None]*dn[None,None,:]
        e=cp.sum(K,axis=(1,2))-cp.asarray(r['raw_difference_um2'])
        if not (cp.max(cp.abs(e))<5.e-6).item():raise ArithmeticError(values(e))
        r.update(gram_um2=values(gram),recon_error_um2=values(e))
        if G==2:
            m=cp.mean(gram,axis=0)
            r['hold_first']=dict(actual_ratio=values(dn[1]/dn[0]),
                conditional_ratio=values(-m[0,1]/m[1,1]),
                residual_um2=values(dn[0]**2*(m[0,0]-m[0,1]**2/m[1,1])))
        end[p]=Y[:,:,0,:2].copy();end[q]=Y[:,:,1,:2].copy()
        out['pairs'][k]=r
        print('split',name,n,k,r['max_error_mm_or_mm2'],r['delta_astig_um'][-1],r['glass_astig_um'][-1],flush=True)
        pulse()
    if allpairs and G!=8:
        P=cp.stack([end[0],end[1],end[2]],axis=2)
        mean=(cp.sum(P*W[None,:,None,None],axis=(1,2))/3.)[:,None,None,:]
        fields=cp.sum((P-mean)**2*W[None,:,None,None],axis=(1,2,3))*(1.e6/3.)
        shape=cp.sum((cp.mean(P,axis=2)-mean[:,:,0])**2*W[None,:,None],axis=(1,2))*1.e6
        color=cp.sum(cp.asarray([u['raw_difference_um2'] for u in out['pairs'].values()]),axis=0)/9.
        out['mean_map_um2']=values(shape)
        out['chroma_um2']=values(color)
        out['split_error_um2']=values(cp.max(cp.abs(shape+color-fields)))
        S=cp.mean(fields)/(625. if G==6 else 400.)
        out.update(spot_um2=values(fields),replay=values(S),replay_error=values(S-score))
        print('score',name,n,out['replay'],out['replay_error'],flush=True)
        if not (cp.abs(S-score)<1.e-10).item():raise RuntimeError('score mismatch')
    pulse(force=True)
    return out
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    start=time.monotonic()
    doc=dict(device=ident(),settings=vars(a),official=False,rows=[],
        errors='image_or_slope entrance_astig_aim split centroid raw_square centered_square',
        notes='raw and centered differences use no wavelength-specific sensor. W uses RMS diagnostics only.')
    mod=module()
    for x in a.sources:
        for n,m in [(16,64),(32,128)] if a.dense else [(16,64)]:
            doc['rows'].append(sample(mod,x,n,m,a.offset,not a.fc))
            doc['wall_s']=time.monotonic()-start;save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sources',nargs='+',default=['r','d','p','w'])
    p.add_argument('--dense',action='store_true')
    p.add_argument('--offset',type=float,default=0.)
    p.add_argument('--fc',action='store_true')
    p.add_argument('--out',required=True)
    main(p.parse_args())
