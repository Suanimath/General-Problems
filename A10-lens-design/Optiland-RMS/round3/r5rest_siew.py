"""Siew 2016. Re-read the three public ZMX prescriptions, no Zemax invocation.

Geometric finite-object diagnostic with three exact F/d/C catalogue lines.
This script only reads plain text directives in these three files.
"""
import json,sys,time
from pathlib import Path
import numpy as np
import q4_core as qc
from r5rest_agf import read_tables,text_results,KEYS
from functools import lru_cache
BASE=Path('../../L04/restore50/new_repro')
OUT=Path('r5rest_runs')
OUT.mkdir(exist_ok=True)
def parse(key):
    path=BASE/'.work/siew'/(key+'.zmx')
    meta=next(t for t in qc.read(BASE/'runs/siew_sources.json') if t['local']==path.name)
    assert qc.sha(path)==meta['sha256']
    rows=[];f={};wave=[];operands=[]
    for s in path.read_bytes().decode('utf16').splitlines():
        t=s.split()
        if not t:continue
        tag=t[0]
        if tag=='SURF':
            assert int(t[1])==len(rows)
            rows.append({})
        if not rows:
            if tag=='WAVM':wave.append(float(t[2]))
            if tag in ('FNUM','RAIM','FTYP','PWAV','YFLN','FWGN','VDXN','VDYN','VCXN','VCYN','VANN'):
                f[tag]=[float(v) for v in t[1:]]
        if rows and tag in ('CURV','DIAM','DISZ'):rows[-1][tag]=float(t[1])
        if tag=='STOP':f['stop']=len(rows)-1
        if tag=='GLAS':rows[-1]['glass']='CDGM:'+t[1]
        if tag=='TYPE':assert t[1]=='STANDARD'
        if tag in ('AXCL','EFFL','OPLT','OPGT','DIVB'):operands.append(t)
    assert wave[:3]==[.4861327,.5875618,.6562725] and f['PWAV']==[2.]
    assert f['FTYP'][:4]==[1.,0.,3.,3.] and f['FNUM'][0]==2.6 and f['RAIM'][0]==0.
    assert f['YFLN'][:3]==[0.,21.,30.] and f['FWGN'][:3]==[1.]*3
    assert not any(any(f[v]) for v in ('VDXN','VDYN','VCXN','VCYN','VANN'))
    assert f['stop']==12 and len(rows)==22
    # Collapse the two AIR dummies. ZMX surface 20 has negative distance
    # to surface 21 and no optical power, physically included in final BFD.
    d=np.array([a['DISZ'] for a in rows])
    c=np.array([a['CURV'] for a in rows])
    r=np.array([a['DIAM'] for a in rows])
    assert not any(c[[0,1,12,20,21]]) and d[0]==240 and d[1]==0
    idx=np.flatnonzero(['glass' in q for q in rows])
    ids=np.array([qc.names.index(rows[j]['glass']) for j in idx])
    assert len(ids)==10
    return dict(doi=meta['doi'],idx=idx,I=ids,d=d,c=c,ap=r,fields=f['YFLN'][:3],operands=operands)
def matrix(t,I):
    n=np.ones((22,3));n[t['idx']]=t.get('catalogue',qc.G)[I]
    A=B=C=D=0.
    A=D=1.
    for i in range(2,20):
        if i==12:r,b=A,B
        p=t['c'][i]*(n[i,1]-n[i-1,1])
        C-=p*A;D-=p*B
        A+=t['d'][i]/n[i,1]*C;B+=t['d'][i]/n[i,1]*D
    return n,-1/C,b/r
def bundle(t,I,h,pu,*,freeze=None):
    n,efl,zep=matrix(t,I)
    if freeze is not None:efl,zep=freeze
    L=t['d'][0]
    obj=np.array([0.,h])[:,None]
    slope=(pu*(efl/5.2)-obj)/(zep+L)
    xy=obj+L*slope
    u=np.vstack((slope,np.ones(slope.shape[1])))
    u/=np.linalg.norm(u,axis=0)
    data=[]
    dot=lambda a,b:(a*b).sum(axis=0)
    min_margin=np.inf;min_step=np.inf
    for k in range(3):
        x=xy.copy()
        v=u.copy()
        prev=0.
        for i in range(2,20):
            c=t['c'][i]
            b=v[2]-c*dot(x,v[:2])
            h2=dot(x,x)
            disc=b*b-c*c*h2
            if disc.min()<=0:raise ValueError('surface outside sphere')
            delta=c*h2/(b+np.sqrt(disc))
            min_step=min(min_step,np.min(prev+delta))
            x+=delta*v[:2]
            z=delta*v[2]
            min_margin=min(min_margin,t['ap'][i]-np.sqrt(dot(x,x)).max())
            normal=np.vstack((-c*x,1.-c*z))
            ratio=n[i-1,k]/n[i,k]
            ca=dot(v,normal)
            ct2=1.-ratio**2*(1.-ca*ca)
            if ct2.min()<=0:raise ValueError('TIR')
            v=v*ratio+normal*(np.sqrt(ct2)-ratio*ca)
            if v[2].min()<=0:raise ValueError('reversed ray')
            air=t['d'][20] if i==19 else 0.
            prev=(t['d'][i]+air-z)/v[2]
            x+=v[:2]*prev
        data.append((x,v[:2]/v[2]))
    return np.stack([q[0] for q in data]),np.stack([q[1] for q in data]),min_margin,min_step
def axial(t,I,freeze=None):
    x,u,_,_=bundle(t,I,0.,np.array([[0.],[.7]]),freeze=freeze)
    focal=-x[:,1,0]/u[:,1,0]
    value=np.sqrt(((focal[0]-focal[1])**2+(focal[1]-focal[2])**2)/2)
    _,e,z=matrix(t,I)
    return dict(efl_mm=e,ep_z_mm=z,focus_shift_mm=focal.tolist(),zone70_rms_um=1000*value,
                focus_band=bool(75<=e<=85),threshold=bool(value<=.0005))
@lru_cache(5)
def pupil(nr,nt):
    z,w=np.polynomial.legendre.leggauss(nr)
    p=np.outer(np.sqrt((1.+z)*.5),np.exp(2j*np.pi*np.arange(nt)/nt)).ravel()
    return np.stack([p.real,p.imag]),np.repeat(w*.5/nt,nt)
def dense(t,I,nr,nt,freeze=None):
    p,w=pupil(nr,nt);fields=[]
    for h in t['fields']:
        X,V,m,tr=bundle(t,I,h,p,freeze=freeze)
        cs=(X@w).mean(0)
        U=X-cs[None,:,None]
        Y=V-(V@w).mean(0)[None,:,None]
        inner=lambda a,b:float(((a*b).sum(1)@w).mean())*1e6
        fields.append(dict(h=h,min_clear_mm=m,min_travel_mm=tr,
                         a=inner(Y,Y),b=inner(U,Y),e=inner(U,U),rms_um=np.sqrt(inner(U,U))))
    a,b,e=[np.mean([f[key] for f in fields]) for key in ('a','b','e')]
    return dict(fields=fields,quadratic_mean_um=np.sqrt(e),mean_field_um=np.mean([f['rms_um'] for f in fields]),
                common_shift_mm=-b/a,common_refocus_um=np.sqrt(e-b*b/a),min_clear_mm=min(f['min_clear_mm'] for f in fields))

def run():
    t0=time.process_time()
    src,finish,optimized=[parse(k) for k in ('start','finish','optimized')]
    assert np.array_equal(src['c'],finish['c']) and np.array_equal(src['d'],finish['d'])
    assert np.array_equal(src['idx'],finish['idx']) and np.array_equal(src['I']!=finish['I'],[1,0,1,0,1,1,1,0,0,0])
    assert np.array_equal(finish['I'],optimized['I'])
    old,provenance=read_tables()
    names=sorted(set(qc.desc(src['I']))|set(qc.desc(finish['I'])))
    historical=qc.G.copy()
    for name in names:historical[qc.names.index(name)]=old[name]
    fixed=matrix(dict(src,catalogue=historical),src['I'])[1:]
    records=[]
    for key,t in zip(KEYS,(src,finish,optimized)):
        I=t['I']
        current=axial(t,I)
        t['catalogue']=historical
        published=text_results(key)
        h=axial(t,I)
        assert abs(h['efl_mm']-published['efl_mm'])<5.e-6
        assert abs(h['ep_z_mm']-published['ep_z_mm'])<5.e-5
        assert abs(h['efl_mm']/2.6-published['epd_mm'])<5.e-6
        row=dict(doi=t['doi'],published=published,current_catalogue=current,names=qc.desc(I),changed_curvatures=int((src['c']!=t['c']).sum()),
                 changed_intervals=int((src['d']!=t['d']).sum()),changed_radii=int((src['ap']!=t['ap']).sum()),
                 stop_semidiam_mm=t['ap'][12],operands=t['operands'],axial=axial(t,I),fixed_ep=axial(t,I,fixed),
                 coarse=dense(t,I,16,64),dense=dense(t,I,32,128))
        records.append(row)
        print(t['doi'],row['axial'],row['dense']['quadratic_mean_um'],row['dense']['min_clear_mm'],flush=True)
    # An independent scalar meridional implementation produced these three values.
    np.testing.assert_allclose([a['axial']['zone70_rms_um'] for a in records],
                [.7279345807856501,.49812678507595665,.4476168304455446],rtol=0.,atol=2.e-9)
    choices=np.flatnonzero(src['I']!=finish['I'])
    table=[]
    for m in range(32):
        I=src['I'].copy()
        ix=choices[(m>>np.arange(5))%2==1]
        I[ix]=finish['I'][ix]
        row=dict(mask=m,swaps=(ix+1).tolist(),**axial(src,I),fixed_ep=axial(src,I,fixed),
                 full=dense(src,I,16,64))
        table.append(row)
    rank=sorted(table,key=lambda row:row['zone70_rms_um'])
    rms=sorted(table,key=lambda row:row['full']['quadratic_mean_um'])
    refocus=sorted(table,key=lambda row:row['full']['common_refocus_um'])
    np.testing.assert_allclose([a['current_catalogue']['zone70_rms_um'] for a in records],
                 [1.434852157591892,.6004862502765642,.5572389502856239],rtol=0.,atol=2.e-9)
    data=dict(catalogues={k:provenance[k] for k in names},stages=records,restricted_choices=table,best_axial=rank[0]['mask'],best_rms=rms[0]['mask'],
              best_refocus=refocus[0]['mask'],finish_rank_axial=rank.index(table[-1])+1,
              finish_rank_rms=rms.index(table[-1])+1,
              evaluation_source='catalogue F,d,C, geometric ray replay, no Zemax',elapsed_s=time.process_time()-t0)
    qc.save(OUT/'siew.json',data)
    print({k:v for k,v in data.items() if k not in ('stages','restricted_choices')})
if __name__=='__main__':run()
