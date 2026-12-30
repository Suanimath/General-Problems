"""Generate a four-variable directed Taylor polynomial over the candidate
region. Recurrences for convolution/root/inverse are the R3 operations.
The analytic design expressions are the normalised D5 angular momenta.
"""
from d5_domain import *
import r3_oct as oct
import ctypes as ct,subprocess,time,math,os
def source4(order):
    p=Path('r2_enclose.cpp').read_text().split('struct J {')[0]
    p=p.replace('constexpr int D=8, K=D*(D+1)/2;',f'constexpr int D=4, K={order};')
    assert 'constexpr int D=4' in p
    labels,t=oct.multi(4,order)
    src=Path('r3_polynomial.cpp').read_text()
    src=src[src.index('inline double rounded_sum'):].replace('i<3;i++','i<4;i++').replace('frame[k*3+i]','frame[k*4+i]')
    c=Path('r3_cap2.cpp').read_text()
    prefix=c.split('struct Last {')[0].replace('j<3;j++','j<2;j++')
    suffix='}\nextern "C" int begin2'+c.split('extern "C" int begin2')[1].split('if(c.v.a')[0]
    suffix=suffix.replace('j<3;j++','j<2;j++')
    assert prefix.count('j<2;j++')==suffix.count('j<2;j++')==1
    suffix=suffix.replace('r=optic.ray(table2[k*3*N+j]);','r=optic.ray(table2[k*3*N+j],I(loc[9+2*k],loc[10+2*k]));')
    suffix=suffix.replace('I iw=inv(I(3.));','I sum;for(int l=0;l<N;l++)sum=sum+I(nodes[3*l+2]); I iw=inv(I(3.)*sum);')
    ret=r'''
        if(c.span().a<=0.)throw Invalid{};
        J score=I(2048.)*((I(2500.)/I(9.))*(a-b*b/c)-I(loc[15])*(optic.scale*optic.scale));
        int pos=0;
        auto put=[&](I v){result[pos++]=v.a;result[pos++]=v.b;};
        for(int k=0;k<NS;k++)put(score.a[k]);
        result[pos++]=score.err;
        put(c.span());put(b.span());put(optic.scale.span());
        return pos;
    }catch(Invalid&){return 0;}
}
'''
    return p+t+src+prefix+Path('d5_polynomial.cpp').read_text()+suffix+ret,labels

def build(degree):
    text,labels=source4(degree)
    key=hashlib.sha256(text.encode()).hexdigest()
    lib=Path('runs/d5_poly_'+key[:14]+'.so')
    if not lib.exists():
        tmp=lib.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-fno-fast-math','-ffp-contract=off','-march=native','-fPIC','-shared','-O3','-x','c++','-','-o',str(tmp)],input=text.encode(),check=True)
        tmp.replace(lib)
    h=ct.CDLL(str(lib));p=ct.c_void_p
    h.begin2.argtypes=[p]*4+[ct.c_int];h.begin2.restype=ct.c_int
    h.profile2.argtypes=[p]*4+[ct.c_int,p];h.profile2.restype=ct.c_int
    return h,key,labels

def run(tag='d5_poly4',domain='d5_domain',degree='4',width='.0065,.00039,.000205,.143',ceiling='.00430057286',sample='1'):
    started=time.monotonic()
    deg=int(degree);step=int(sample)
    a=json.load(open('runs/'+domain+'.json'));key=a['key']
    x=refpoint(key);x[2]=Q(1,101)
    lens=report(key);L=np.array([v['refractive_indices_FdC'] for v in lens['geometry']['elements']])
    prefix=np.array(a['shape'])
    # The table uses exactly the two front curvatures, thickness and a
    # propagation of zero at the second vertex. The inherited structure
    # reads axial distances after three curvature slots.
    assert np.array_equal(prefix,fread_as_array(key))
    geom=np.vstack([prefix[:2],np.zeros((1,2)),prefix[2:]])
    nodes,_,angles=pupil()
    nodes=nodes[::step].copy();nodes[:,2]*=step
    frame=np.eye(4);ext=np.array([float(v)for v in width.split(',')])
    assert len(ext)==4 and min(ext)>0.
    loc=np.array(sum([iv.bracket(v).pair()for v in x[:4]],[])+[-.00155]+angles[:,0].ravel().tolist()+[float(ceiling)])
    h,src,labels=build(deg)
    n=len(nodes);args=[geom,L,angles,nodes]
    assert all(v.flags.c_contiguous and v.dtype==float for v in args)
    size=h.begin2(*[v.ctypes.data for v in args],n)
    assert size==n*9
    print('model',tag,deg,'features',len(labels),'rays',size,'after compile',time.monotonic()-started,flush=True)
    raw=np.empty(len(labels)*2+7)
    args=[loc,frame,ext,nodes]
    assert all(v.flags.c_contiguous and v.dtype==float for v in args)
    count=h.profile2(*[v.ctypes.data for v in args],n,raw.ctypes.data)
    assert count==len(raw) and np.isfinite(raw).all(),(count,len(raw))
    A=raw[:-7].reshape(-1,2)
    T=dict((tuple(k),j)for j,k in enumerate(labels))
    e=np.eye(4,dtype=int)
    M=np.array([[A[T[tuple(l+g)]].mean()*(1 if i==j else .5) for i,g in enumerate(e)]for j,l in enumerate(e)])
    spectra=np.linalg.eigvalsh(M)
    by_degree=[float(sum(max(abs(l),abs(r))for (l,r),u in zip(A,labels)if sum(u)==d))for d in range(deg+1)]
    out=dict(tag=tag,key=key,system=domain,source=src,degree=deg,sampling_step=step,extent=ext.tolist(),
        center=[str(t)for t in x[:4]],loc=loc.tolist(),frame=frame.tolist(),ceiling=float(ceiling),
        front=geom.tolist(),indices=L.tolist(),rays=n*9,labels=labels,enclosure=A.tolist(),error=float(raw[-7]),
        norm=raw[-6:-4].tolist(),range=raw[-2:].tolist(),eigenvalues=spectra.tolist(),magnitudes=by_degree,elapsed=time.monotonic()-started)
    print('coeff',A[:5].mean(axis=1),'constant',A[0],'spectrum',spectra,'tail',raw[-7],flush=True)
    print('sizes',by_degree,'seconds',out['elapsed'],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
def fread_as_array(key):
    a=exact(report(key))
    return np.array([iv.bracket(q).pair()for q in [a[0],a[1],a[3],Q(0)]])
if __name__=='__main__':run(*sys.argv[1:])
