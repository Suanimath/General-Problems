"""Host algebra checks for the common-focus trust step. No material search."""
from r3_shell import *


@lru_cache(None)
def linear():
    text=Path('r3_shell.cu').read_text()
    pre=Path('r3_shell.cpp').read_text()
    pre+='\nnamespace shell {\nRAY double radius'+text.split('RAY double radius')[1].split('extern "C"')[0]
    pre+='\nnamespace shell {\n// Trial merits'+text.split('// Trial merits')[1].split('// State per pair')[0]
    pre+='''
extern "C" bool run(double*m,double*z,double*g,double*h,double*out,double*loss){
    double y[9];for(int j=0;j<9;j++)y[j]=z[j];
    if(!shell::process(m,z,g,0.,h))return false;
    y[6]+=h[36];return shell::step(h,y,.31,1.e6,out,*loss);
}
'''
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)/'model.so'
        subprocess.run(['g++','-O3','-ffp-contract=off','-std=c++17','-shared','-fPIC','-x','c++','-','-o',str(dest)],
                 input=pre.encode(),check=True)
        lib=ct.CDLL(str(dest))
        lib.run.argtypes=[ct.c_void_p]*6
        lib.run.restype=ct.c_bool
    return lib


def run():
    table=[]
    for row in read('runs/r3lastangle.json'):
        z,i,s=load(row['key'])
        g=G[i]
        nodes=small(5,4)
        _,X=compare(z,g,nodes)
        M=X.T@X
        m=np.r_[M[np.tril_indices(8)],10.,10.,.75,1.]
        h=np.zeros(40);y=z.copy();loss=np.zeros(1)
        assert linear().run(*[v.ctypes.data for v in (m,z,g,h,y,loss)])
        delta=-M[7,0]/M[7,7]
        scales=np.array([.052,.36,.34,1.5,.052,.42,.6])
        A=X[:,1:]*scales
        residual=X[:,0]+delta*X[:,7]
        T=np.column_stack((residual,A))
        H=T.T@T;v=h[:36]
        err=np.linalg.norm(H[np.tril_indices(8)]-v)/(1.+np.linalg.norm(H))
        assert err<1.e-11 and abs(delta-h[36])<1.e-10
        S=H[1:,1:]+np.diag([.31]*6+[0.])
        d=-np.linalg.solve(S,H[1:,0]);offset=z[:7].copy()
        offset[6]+=delta
        line=offset+scales*d
        active=np.any(line<np.array([1.e-8,-1.e3,-1.e3,.200001,.0000004,.200001,-200.]))
        if not active:
            step=np.max(abs(line-y[:7]))
            assert step<1.e-8
        else:step=None
        rem=(y[:7]-offset)/scales
        predicted=residual@residual-np.linalg.norm(residual+A@rem)**2
        assert abs(predicted-loss[0])<1.e-9
        table.append(dict(key=row['key'],active=bool(active),relative=err,move=step,drop_error=abs(predicted-loss[0])))
    print(len(table),max(t['relative']for t in table),sum(t['active']for t in table))
    Path('runs/r3shell_step.json').write_text(json.dumps(table,indent=2)+'\n')


if __name__=='__main__':run()

