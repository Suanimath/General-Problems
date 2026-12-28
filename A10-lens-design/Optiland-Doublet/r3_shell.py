"""Compare two output-angle variations with seven direct complex derivatives."""
from r3_bend import small
from r3_bridge import *
from r3_action import action
from r3_adjoint import gaussian
from hashlib import sha256


@lru_cache(None)
def abi():
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'shell.so'
        subprocess.run(['g++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-fPIC',
                        '-shared','r3_shell.cpp','-o',str(so)],check=True)
        lib=ct.CDLL(str(so));h=ct.c_void_p
        lib.twist.argtypes=[h,h,h,h,ct.c_int,h];lib.twist.restype=ct.c_int
    return lib


def angles():
    a=np.pi*np.arange(3)/120.
    return np.column_stack((np.sin(a),np.cos(a)))


def values(x,g,nodes,der=True):
    z=np.ascontiguousarray(x);g=np.ascontiguousarray(g)
    p=angles();n=len(nodes)
    args=[z,g,nodes,p]
    assert all(x.dtype==np.float64 and x.flags.c_contiguous for x in args)
    D=np.empty((3,3,n,2,9))
    assert abi().twist(*[x.ctypes.data for x in args],n,D.ctypes.data)
    D=D[...,:8].copy()
    return D


def compare(x,g,nodes):
    G0=values(x,g,nodes)
    a=angles();p=np.column_stack((a[:,0]*0.,a[:,0]))[:,None,None,:]
    q=6.25*nodes[None,None,:,:2]
    def apply(z):
        c,t,_=gaussian(z[None,:],g[None,:,:],100.+z[8],np)
        X,P,_,_=action(np.array(c).ravel(),np.array(t).ravel(),g,q,p)
        return X
    M=np.stack([apply(x)]+[apply(x+1.e-21j*e).imag*1.e21 for e in np.eye(9)[:7]],axis=-1)
    err=np.max(abs(G0-M),axis=(0,1,2,3))
    return err,canonical(G0,nodes)*1.e3


def run():
    rows=[]
    for r in read('runs/r3lastangle.json'):
        key=r['key'];x,i,s=load(key);assert s==10
        smallerr,v=compare(x,G[i],small())
        e,w=compare(x,G[i],grid(5)[0][1:-2].copy())
        sc=float(w[:,0]@w[:,0]/400.)
        print(key,sc,np.max(e),np.max(smallerr))
        assert abs(sc-report(key)['score'])<1.e-10
        assert np.max(e)<1.e-8 and np.max(smallerr)<1.e-8
        rows.append(dict(key=key,error=e.tolist(),small_error=smallerr.tolist(),score=sc))
    doc=dict(cases=rows,error=np.max([r['error']for r in rows],axis=0).tolist(),
         cpp=sha256(Path('r3_shell.cpp').read_bytes()).hexdigest(),samples=len(rows)*9*(512+9))
    Path('runs/r3shell.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run()

