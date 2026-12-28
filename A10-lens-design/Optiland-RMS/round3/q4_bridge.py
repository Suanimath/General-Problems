"""Re-anchor between two spectral prescriptions.
Intermediate material coordinates are a relaxation only, never exported.
"""
from q4_anchors import *
def refine(x,d,key,source):
    F=CPU(d,14)
    x,c=tune(x,F,3200.,45,damping=1e-4,it=5)
    for j in range(4):
        a=exact(x,d,14,1.e-5)
        y,mineig=projected(x,a)
        norm=float(np.linalg.norm(a['L'][:23]))
        if y is None or norm<2.e-8 or j==3:break
        row=F(y,1,5)
        if row is None or row[1].min()<-1.e-5 or np.linalg.norm(row[0][0])>np.linalg.norm(a['spot'])+1.e-5:break
        x=y
    del a['nonlinear']
    V=np.linalg.qr(np.column_stack((a['J'],a['spot'])),mode='r')
    a['J']=V[:,:-1];a['spot']=V[:,-1]
    mu=x[25:].reshape(6,3)
    q=dict(**d,relaxed=True,source_relaxed=source,coordinates=mu.tolist(),rms_relaxed=float(np.linalg.norm(a['spot'])),residue=norm,
         shape_eigen=float(mineig))
    for name in ['z','ids','proxy_um','margin','slack','stationarity','shape_min']:q.pop(name,None)
    print(key,'min',q['rms_relaxed'],'gradient',norm,'shape',mineig,'act',a['act'],flush=True)
    np.savez_compressed('models/'+key+'.npz',**a)
    save('models/'+key+'.json',q)
    return x
def make(label,source='q4pv3',index='0',levels='.20,.38,.55,.72'):
    p=read('runs/'+source+'.json')
    key=p['source'];a=dict(np.load('models/'+key+'.npz'))
    d=read('models/'+key+'.json');i=np.load('models/'+source+'.npz')['I'][int(index)]
    x0=a['x'];x=x0.copy();dh=h[i].ravel()-x[25:]
    paths=stages(d,((7,12.,32),(13,120.,45)))
    for k,t in enumerate(map(float,levels.split(','))):
        x[25:]=x0[25:]+t*dh
        x,r=chain(x,paths)
        x=refine(x,d,label+str(k),dict(origin=key,endpoint=desc(i),source=source,t=t))
if __name__=='__main__':make(*sys.argv[1:])
