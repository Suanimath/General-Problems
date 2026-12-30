"""Reproduce ascertainable parts of the historical dispersion-vector study.

This is a controlled alternate-catalog replay, not an exact reproduction of
the Zemax 6 Schott '96 cases. Table V 1983 visible dispersion data are read
by hash from opticalglass. Numeric assumptions are reported alongside results.
"""
from pathlib import Path
from functools import lru_cache
import ctypes as c, json, hashlib, os, subprocess, sys, time
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr
from d5gc_expert import simple
from d5gc_source import digest
import d5gc_robb as robb
URL='https://raw.githubusercontent.com/mjhoptics/opticalglass/3e6527bea03c50f867079c9422969224515ecf2f/src/opticalglass/data/robb1983_data_final.txt'
SHA='0ad22f34eb7ef2c33278c9ee6a36d8ff3770ecb5423e9f90415b1a12f6be13f6'
WAVE=np.array([.486,.589,.656])
def omega(x):return x/(1+2.5*x)
def table(source=None):
    if source is None:blob=subprocess.check_output(['curl','-fsSL','--retry','6','--retry-all-errors','--max-time','25',URL])
    else:blob=Path(source).read_bytes()
    assert digest(blob)==SHA
    pairs=[]
    for line in blob.decode('utf-8').split('#OHARA')[0].splitlines():
        w=line.split()
        if not w or w[0][0]=='#':continue
        try:q=np.array([float(x)for x in w[1:4]])
        except ValueError as exc:
            raise ValueError('bad catalog line '+repr(line)) from exc
        assert 1.2<q[0]<2.3 and q[1]<0, line
        pairs.append((w[0],q))
    assert len(pairs)==len(set(k for k,x in pairs))
    return [k for k,x in pairs],np.array([x for k,x in pairs])
def spectral(B,ref=.574):
    om=omega(WAVE-ref)
    return B[:,0,None]+B[:,1,None]*om+B[:,2,None]*om**2
def vectors(B,L):
    eta=B[:,1:]/(B[:,0,None]-1)
    theta=np.degrees(np.arctan2(eta[:,1],-eta[:,0]))
    V=(L[:,1]-1.)/(L[:,0]-L[:,2]);P=(L[:,0]-L[:,1])/(L[:,0]-L[:,2])
    I,J=np.nonzero(V[:,None]>V[None])
    score=np.abs((P[I]-P[J])/(V[I]-V[J]))
    return eta,theta,V,P,I,J,score
def replay(labels,B):
    idx=labels.index;L=spectral(B)
    eta,theta,V,P,I,J,ds=vectors(B,L)
    ang=abs(theta[I]-theta[J]);delta=abs(eta[I,0]-eta[J,0])
    assert np.max(ang)<90.
    kk=np.flatnonzero(ang<=4.)
    order=kk[np.argsort(ang[kk],kind='stable')]
    largest=kk[np.argsort(-delta[kk],kind='stable')]
    cohorts={}
    def names(rows):return [labels[i]+'/'+labels[j] for i,j in zip(I[rows],J[rows])]
    def choose(key,rows):cohorts[key]=names(rows)
    # Actual list is unavailable. The following rules stress-test the missing
    # ordering rather than quietly assuming that all pair lists are the same.
    choose('spread_tight_78',order[:78])
    choose('spread_spacing_78',order[np.rint(np.linspace(0,len(order)-1,78)).astype(int)])
    choose('spread_largest_delta_78',largest[:78])
    robust=order[delta[order]>.02]
    choose('spread_and_delta02_78',robust[:78])
    choose('trad_78',np.argsort(ds,kind='stable')[:78])
    for front in ('BK7','SK2'):
        r=np.flatnonzero(I==idx(front))
        r=r[np.argsort(-delta[r],kind='stable')]
        choose(front+'_eta',r)
        if front=='SK2':choose(front+'_fast',r[:8])
        if front=='BK7':choose(front+'_trad35',r[np.argsort(ds[r],kind='stable')[:35]])
    j=np.flatnonzero((I==idx('FK54'))&(J==idx('KZFSN2')))[0]
    cohorts['example']=['FK54/KZFSN2']
    anchor=int(idx('BK7'))
    numbers=dict(glasses=len(B),ordered_high_v_first=len(I),within_4deg=len(order),
       within_4deg_by_min_delta={str(t):int(np.sum(delta[order]>=t))for t in (.01,.02,.03,.04)},
       example=dict(name='FK54/KZFSN2',angle=ang[j],delta_eta1=delta[j],eta=eta[[I[j],J[j]]],
              reference_indices=L[[I[j],J[j]]],traditional=ds[j]),
       BK7_calibration={'589nm_ref_574':L[anchor,1],'589nm_ref_5875618':spectral(B,.5875618)[anchor,1]})
    groups={}
    for key,v in cohorts.items():
        f=2.5 if key=='SK2_fast'else 3.5
        for name in v:groups.setdefault((name,f),[]).append(key)
    lut={name:j for j,name in enumerate(names(slice(None)))}
    def data(name):
        j=lut[name]
        return dict(angle=ang[j],delta_eta1=delta[j],delta_partial=abs(P[I[j]]-P[J[j]]),traditional=ds[j],
                    abbes=V[[I[j],J[j]]].tolist(),indices=L[[I[j],J[j]]].copy('C'))
    return numbers,cohorts,groups,data

# Spherical refraction and axial intercepts at a single paraxial sensor.
# w=0 rows are rim checks on the geometry. Lengths in millimeters.
SRC=r"""
namespace d4 {
extern "C" int d5gc_hist(const double*z,const double*G,int n,const double*data,double *out,double *b) {
    Path l;
    if(!l.init(z,G,0))return -1;
    auto c=l.c;auto d=l.d; double h[4]={},flight=1.e10;double maxdev=0.;
    if(l.A<=0.)return -2;
    for(int k=0;k<3;k++)for(int j=0;j<n;j++){
        double r=data[2*j],w=data[2*j+1];
        Ray q{r,0.,0.,0.,1.};double prev=1.e20;
        for(int i=0;i<4;i++){
            Cap p;Ray o{};
            if(!hit(q,c[i],p)||!refract(q,l.N[k][i]/l.N[k][i+1],p,o))return -3;
            h[i]=max(h[i],abs(p.x));flight=min(flight,prev+p.s);
            prev=(d[i]-p.z)/o.n;
            o.x=p.x+prev*o.l;q=o;
        }
        double x=q.x+l.F*l.A*q.l/q.n;
        out[n*k+j]=w*x;
        maxdev=max(maxdev,abs(x));
    }
    double t1=max(h[0],h[1]),t2=max(h[2],h[3]),rim=min(t1,t2);
    double slack[6]={d[0]+sag(c[1],t1)-sag(c[0],t1)-.4,
                 d[2]+sag(c[3],t2)-sag(c[2],t2)-.4,
                 d[1]+sag(c[2],rim)-sag(c[1],rim)-.015,
                 1.-max(abs(c[0]),abs(c[1]))*t1,
                 1.-max(abs(c[2]),abs(c[3]))*t2,
                 flight-.015};
    for(int j=0;j<6;j++)out[3*n+j]=2.*min(0.,slack[j]);
    b[0]=maxdev;b[1]=l.fc;b[2]=l.A*l.F;b[3]=c[3];b[4]=*std::min_element(slack,slack+6);
    b[5]=flight;b[6]=t1;b[7]=t2;
    return 1;
}
}
"""
@lru_cache(None)
def kernel():
    code=Path('d4_native.cpp').read_bytes()+SRC.encode()
    dst=Path('runs/d5gc_hist_'+digest(code)[:15]+'.so')
    if not dst.exists():
        tmp=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-fno-fast-math','-ffp-contract=off','-O3','-march=native',
              '-fPIC','-shared','-x','c++','-','-o',str(tmp)],input=code,check=True)
        tmp.replace(dst)
    lib=c.CDLL(str(dst));p,j=c.c_void_p,c.c_int
    lib.d5gc_hist.argtypes=[p,p,j,p,p,p]
    return lib.d5gc_hist
@lru_cache(None)
def pupil(f,dense):
    if not dense:
        u,w=np.polynomial.legendre.leggauss(10)
        r=np.r_[np.sqrt(.5+.5*u),1.];w=np.r_[np.sqrt(w/6),0.]
    else:
        r=np.linspace(0.,1.,2049)
        w=np.zeros_like(r)
    return np.ascontiguousarray(np.column_stack([r*50./f,w]))
def solve_case(d,f,limit=72):
    n,m=d['indices'][:,1]
    v,w=d['abbes']
    P=np.clip(v/(v-w),1.12,2.65 if f==3.5 else 2.1)
    z=np.zeros(9);info=np.zeros(8)
    G=d['indices']
    func=kernel()
    trials=0;bad=0;solves=[];push=0
    order=np.array([1.,1.,1.,1.,.1,1.])
    def residual(x,dense=False):
        nonlocal trials,bad
        trials+=1
        z[:6]=x*order
        points=pupil(f,dense)
        y=np.zeros(len(points)*3+6)
        ret=func(z.ctypes.data,G.ctypes.data,len(points),points.ctypes.data,y.ctypes.data,info.ctypes.data)
        if ret!=1:
            bad+=1
            y[:3]=x[:3]*.1;y[-1]=1.e2
            info.fill(np.nan)
        return y
    low=np.array([-7.,-7.,-7.,.15,.02,.15])
    high=np.array([7.,7.,7.,2.0,1.,1.5])
    for frac in (.48,.65):
        p=P/(n-1);t=1. if f==3.5 else 1.45
        x=np.array([frac*p,(frac-1)*p,(frac-1)*p,t,.3,.46])
        for k in range(9):
            if residual(x)[-1]<100.:break
            x[:3]*=.86
        if k==8 and residual(x)[-1]>=100.:continue
        r=least_squares(residual,x,bounds=(low,high),max_nfev=limit,ftol=1.e-9,gtol=1.e-10,xtol=1.e-9)
        push+=r.njev
        vec=residual(r.x);rms=np.linalg.norm(vec[:-6])*1.e3
        residual(r.x,True)
        if not np.isfinite(info).all()or info[4]<-1.e-6:continue
        phi=(n-1)*(.01*(z[0]-z[1])+.001*z[3]*(n-1)*z[0]*z[1]/n)
        psi=(m-1)*(.01*z[2]-info[3]+.1*z[5]*(m-1)*z[2]*info[3]/m)
        valid=bool(phi>0 and psi<0)
        if not valid:continue
        solves.append(dict(rms_um=rms,max_radius_um=info[0]*1.e3,fc_um=info[1]*1.e3,
               bfl_mm=info[2],curvature_1_mm=[*(.01*z[:3]),info[3]],thickness_mm=10*z[3:6],
               margin=info[4],nearest=info[5],phi=phi,psi=psi,solver_status=r.status))
    best=min(solves,key=lambda v:v['rms_um'])if solves else None
    return dict(accepted=len(solves),trials=trials,bad=bad,gradient_calls=push,best=best)
def stats(rows,cohorts):
    out={}
    for key in cohorts:
        valid=[r for r in rows if key in r['groups'] and r['best']]
        record=dict(attempts=len(cohorts[key]),accepted=len(valid))
        if valid:
            y=np.array([r['best']['max_radius_um']for r in valid])
            record['radius_um_quantiles']=np.quantile(y,[0.,.25,.5,.75,1.])
            record['best']=valid[int(np.argmin(y))]['pair']
        if len(valid)>=6:
            record['spearman_radius']={a:spearmanr(y,[r[a]for r in valid]).statistic
                for a in ['angle','delta_eta1','traditional','delta_partial']}
        out[key]=record
    return out
def run(tag='d5gc_historic',source='-',limit='72'):
    rows=robb.raw(None if source=='-'else source,all_rows=True)
    labels,B,ind=robb.parse([x for x in rows if x.startswith('SCHOTT ')])
    ind['order']=robb.order(rows)
    ind['all_sha256']=robb.ALL_SHA
    print('patent catalog',ind,flush=True)
    try:ind['transcription']=robb.compare(labels,B,table())
    except (subprocess.CalledProcessError,OSError,AssertionError,ValueError) as exc:
        ind['archive_download_error']=repr(exc)
    Path('runs/d5gc_robb.json').write_text(json.dumps(ind,indent=1,default=simple)+'\n')
    numbers,cohorts,groups,data=replay(labels,B)
    print('public coefficients',numbers,flush=True)
    cfg=dict(data=robb.URL,data_sha256=robb.SHA,verification_data=URL,verification_sha256=SHA,
        catalog_audit=ind,source_sha256=digest(Path(__file__).read_bytes()+Path('d4_native.cpp').read_bytes()+Path('d5gc_robb.py').read_bytes()),
        wavelength_um=WAVE,base_um=.574,focus_mm=100.,fit='equal-weight on-axis RMS at d paraxial image',
        geometric='max over 2049 uniformly spaced radii per color, axis included',
        min_thickness_mm=1.5,gap_mm=[.02,1.],solver_limit=int(limit))
    folder=Path('runs/'+tag+'_parts');folder.mkdir(exist_ok=True)
    cfgname=folder/'config.json'
    if cfgname.exists():assert json.loads(cfgname.read_bytes())==json.loads(json.dumps(cfg,default=simple))
    else:cfgname.write_text(json.dumps(cfg,default=simple,indent=1))
    rows=[]
    kernel()
    for j,((name,f),keys)in enumerate(groups.items()):
        fp=folder/('part%04d.json'%j)
        if fp.exists():row=json.loads(fp.read_bytes());assert row['pair']==name
        else:
            start=time.process_time()
            d=data(name)
            fit=solve_case(d,f,int(limit))
            del d['indices']
            row=dict(pair=name,fno=f,groups=keys,cpu_s=time.process_time()-start,**d,**fit)
            tmp=fp.with_suffix('.tmp')
            tmp.write_text(json.dumps(row,default=simple,allow_nan=False));tmp.replace(fp)
        rows.append(row)
        if j%64==0:print(j,len(groups),name,flush=True)
    metrics=stats(rows,cohorts)
    out=dict(**cfg,numbers=numbers,cohorts=cohorts,statistics=metrics,cases=rows,
             total_cpu_s=sum(r['cpu_s']for r in rows),valid=sum(bool(r['best'])for r in rows))
    Path('runs/'+tag+'.json').write_text(json.dumps(out,default=simple,allow_nan=False,indent=1)+'\n')
    print('historic',len(rows),out['valid'],out['total_cpu_s'],metrics['example'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
