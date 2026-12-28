"""Obtain shape-stationary prescriptions from the historical soft-catalogue search."""
from q4_bridge import *
def run(*ids):
    book=np.load('models/hullroot.npz');xlist=book['x']
    d0=read('models/fixed2.json')
    for v in ids:
        j=int(v)
        x=xlist[j].copy()
        d=d0.copy()
        f=stages(d,((7,8.,30),(13,110.,38),(14,600.,40)))
        r=CPU(d,14)(x,1,5)
        print(v,'initial',book['c'][j],np.linalg.norm(r[0][0]),r[1][0].min())
        x,c=chain(x,f)
        x=refine(x,d,'q4hu'+v,dict(origin='hullroot',index=j,hash=sha('models/hullroot.npz')))
if __name__=='__main__':run(*sys.argv[1:])
