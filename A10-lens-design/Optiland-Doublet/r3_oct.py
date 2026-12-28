"""An outward-rounded Taylor model for the full physical eight-dimensional
front-tangent chart. The model is centred at the r3focus shape and f=101.
Each error bound scales as ||z||_inf^(order+1); inner restrictions can
therefore be checked without compiling and tracing the same model again.
"""
from r3_region import *
import resource


def multi(dim,k):
    labels=[]
    for j in range(k+1):
        labels.extend([tuple(int(t.count(i))for i in range(dim))
             for t in itertools.combinations_with_replacement(range(dim),j)])
    # One occurrence for each ordered product whose total degree is <= k.
    index={a:j for j,a in enumerate(labels)}
    sep=[0];L=[];R=[]
    for p in labels:
        for w in itertools.product(*[range(a+1)for a in p]):
            L.append(index[w]);R.append(index[tuple(a-b for a,b in zip(p,w))])
        sep.append(len(L))
    assert len(L)==comb(k+2*dim,k) and len(labels)==comb(k+dim,k)
    def integers(name,lst):
        return 'static constexpr int '+name+'[]={' + ','.join(map(str,lst))+'};\n'
    tab='constexpr int NS='+str(len(labels))+';\n'
    tab+=integers('column',list(range(1,dim+1)))+integers('deg',[sum(z)for z in labels])
    tab+=integers('left_idx',L)+integers('right_idx',R)+integers('split_at',sep)
    return labels,tab


def source8(k):
    p=Path('r2_enclose.cpp').read_text()
    a=p.split('struct J {')[0].replace('K=D*(D+1)/2','K='+str(k))
    labels,b=multi(8,k)
    c=Path('r3_polynomial.cpp').read_text()
    c='inline double rounded_sum'+c.split('inline double rounded_sum')[1]
    c=c.replace('i<3;i++)r.a[column[i]]=I(frame[k*3+i])','i<D;i++)r.a[column[i]]=I(frame[k*D+i])')
    assert 'frame[k*D+i]' in c and 'widths[i]'in c
    d='struct XY'+p.split('struct XY')[1].split('put(optic.f0)')[0]
    # Keep the original first seven physical coordinates, including the
    # shift from the original d Gaussian focus, and translate only f.
    d=d.replace('variable(f0,7,frame)','variable(I(101.),7,frame)')
    d=d.replace('c[j].c','c[j].a[0]').replace('d[j].c','d[j].a[0]')
    d=d.replace('.v.a','.span().a')
    assert d.count('variable(I(101.)')==1
    d+='''
        for(int j=0;j<NS;j++)put(score.a[j]);
        result[pos++]=score.err;
        return pos;
    }catch(Invalid&){return 0;}
}
'''
    return a+b+c+d,labels


def compile8(k):
    text,labels=source8(k)
    with tempfile.TemporaryDirectory()as td:
        name=Path(td)/'model.so'
        subprocess.run(['g++','-std=c++17','-fPIC','-O3','-ffp-contract=off','-fno-fast-math','-shared',
              '-x','c++','-','-o',str(name)],input=text.encode(),check=True)
        lib=ct.CDLL(str(name))
        lib.certify.argtypes=[ct.c_void_p]*6+[ct.c_int,ct.c_void_p]
        lib.certify.restype=ct.c_int
    return lib,labels,sha256(text.encode()).hexdigest()


def source_data():
    key='r3focus';d=report(key)
    surf=d['prescription']['surfaces'][1:]
    lens=np.array([s['radius_mm']for s in surf]+[s['thickness_after_mm'] for s in surf])
    glass=np.array([g['refractive_indices_FdC']for g in d['geometry']['elements']])
    basis=np.array(read('runs/r2_certexact.json')['frame'])
    nodes,_,ang=pupil()
    return lens,glass,basis,ang,nodes


def fitted_frame(B,origin='r3oct3'):
    # First-order predictor of the stationary slice as f varies. This is
    # only a choice of coordinates. The subsequent bounds treat all its
    # components as exact binary numbers, irrespective of fitting error.
    d=read('runs/'+origin+'.json')
    assert d['frame']==B.tolist() and d['rays']==9216
    M=np.zeros((8,8))
    for p,(l,h) in zip(d['exponents'],d['bounds']):
        if sum(p)==2:
            i,j=np.repeat(np.arange(8),p)
            M[i,j]=M[j,i]=.5*(l+h)*(1+(i==j))/(d['extent'][i]*d['extent'][j])
    T=B.copy()
    T[:7,-1]=B[:7,:7]@np.linalg.solve(M[:7,:7],-M[:7,7])
    return T


def run(tag='r3oct3',degree=3,radius=.001,focus=.01,nrings=16,tilt=0):
    start=time.monotonic()
    soft,hard=resource.getrlimit(resource.RLIMIT_STACK)
    if 0<soft<64*2**20:resource.setrlimit(resource.RLIMIT_STACK,(min(hard if hard>0 else 1<<30,64*2**20),hard))
    lib,labels,digest=compile8(degree)
    x,g,B,ang,nodes=source_data()
    if tilt:B=fitted_frame(B)
    if nrings!=16:
        from r3_bend import small
        v=small(nrings,max(3,nrings))
        nodes=np.concatenate([v,v*np.array([-1.,1.,1.])])
        nodes[:,2]*=.5
    extent=np.array([radius]*7+[focus],dtype=float)
    raw=np.zeros(2*len(labels)+1)
    inp=[x,g,B,extent,ang,nodes]
    assert all(v.flags.c_contiguous and v.dtype==np.float64 for v in inp)
    print(tag,'terms',len(labels),'nodes',len(nodes),'compile',time.monotonic()-start)
    s=lib.certify(*[i.ctypes.data for i in inp],len(nodes),raw.ctypes.data)
    assert s==len(raw) and np.isfinite(raw).all(),s
    value=raw[:-1].reshape(-1,2)
    assert np.all(value[:,1]>=value[:,0])
    norm=np.bincount(list(map(sum,labels)),weights=np.max(abs(value),axis=1))
    doc=dict(tag=tag,key='r3focus',degree=degree,fixed_f_center=101.,extent=extent.tolist(),
         input_lens=x.tolist(),glass=g.tolist(),frame=B.tolist(),rays=len(nodes)*9,exponents=labels,
         bounds=value.tolist(),tail=raw[-1],norm=norm.tolist(),sha256=digest,seconds=time.monotonic()-start)
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('norm',norm,'tail',raw[-1],'seconds',doc['seconds'])


if __name__=='__main__':
    run(*sys.argv[1:2],*map(int,sys.argv[2:3]),*map(float,sys.argv[3:5]),*map(int,sys.argv[5:7]))

