"""Brief nonlinear ranking of simultaneous dispersion-preserving starts.
The stored seed remains unaltered; the subsequent route performs its own checks.
"""
from q4_spectral import *
def run(label,source,keys='1234567',cap='68'):
    src=np.load('models/'+source+'.npz');name=str(src['anchor'])
    d=read('models/'+name+'.json')
    x0=np.load('models/'+name+'.npz')['x']
    F=CPU(d,4)
    cap=int(cap)
    t=time.monotonic();table={}
    for k in keys:
        X=src['x'+k];I=src['I'+k]
        out=[];direct=0
        for j,x in enumerate(X):
            for ratio in (1.,.60,.30,.12):
                g=x.copy();g[:25]=x0[:25]+ratio*(x[:25]-x0[:25])
                q=F(g,1,4)
                if q is None:continue
                if ratio==1. and merit(q[0][0],q[1][0],1.)>250.**2:continue
                y,v=tune(g,F,.9,5,damping=.003,it=3)
                if v>=1.e8:continue
                if ratio==1.:direct+=1
                out.append((v,ratio,j))
                break
        print('prescreen',k,len(X),len(out),direct,'time',time.monotonic()-t,flush=True)
        keep=sorted(out)[:cap]+sorted(v for v in out if v[1]==1.)[:cap//3]
        mask=np.array(list(dict.fromkeys(y[2] for y in keep)),int)
        table['x'+k]=X[mask];table['I'+k]=I[mask];table['parent'+k]=mask
    np.savez_compressed('models/'+label+'.npz',anchor=name,**table)
if __name__=='__main__':run(*sys.argv[1:])
