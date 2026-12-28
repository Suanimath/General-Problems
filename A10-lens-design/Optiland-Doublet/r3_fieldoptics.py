"""Test cross-field quadrature on the same optical problems, without refitting."""
from r3_shell import *
import r3_cubature as cb
from r3_fieldrule import get


def normal(x,g,tables):
    y=[canonical(values(x,g,u)[i:i+1],u)for i,u in enumerate(tables)]
    b=np.vstack(y)*1000.
    return b.T@b


def run(tag='r3interfield_optics',src='r3interfield'):
    tests=[];refs=[]
    for r in read('runs/r3lastangle.json'):
        x,p,s=load(r['key'])
        assert s==10
        h=cb.normal(x,G[p],None)
        assert abs(h[0,0]/400.-report(r['key'])['score'])<1.e-10
        refs.append((r['key'],x,G[p],h))
    for degree in (3,5,7):
        nodes=get(degree,src)
        cases=[];err=[]
        for key,x,g,H in refs:
            A=normal(x,g,nodes)
            h=np.sqrt(np.diag(H))
            e=abs(H-A)/h[:,None]/h[None,:]
            c=[float(e[0,0]),float(e[1:,0].max()),float(e.max())]
            err.append(c)
            cases.append(dict(key=key,relative=c,exact=H[0,0]/400.,approx=A[0,0]/400.))
        s=dict(degree=degree,profile=[len(v)for v in nodes],rays=3*sum(map(len,nodes)),
                median=np.median(err,axis=0).tolist(),maximum=np.max(err,axis=0).tolist(),cases=cases)
        print(degree,s['rays'],s['median'],s['maximum'])
        tests.append(s)
    Path('runs/'+tag+'.json').write_text(json.dumps(tests,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

