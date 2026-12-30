"""Recover seed outside the initial positive-exit-height search chart."""
from d5_cells import *
from copy import copy
def test(tag='d5_catch',src='d5_cellsW'):
    r=json.load(open('runs/'+src+'.json'))
    a=np.load('models/'+r['src']+'.npz')
    missing=sorted(set(range(len(a['z'])))-{v['row'] for v in r['observations']})
    charts=json.load(open('runs/'+r['src']+'.json'))['keys']
    rows=[]
    trial=use_with(frombase,{'region':lambda *a:region(*a,ymin=.35)})
    for j in missing:
        x,i,s,t=[a[g][j] for g in ('z','I','s','group')]
        M,h,k=frame(x,i)
        B,b,u,v,f,z=M[0]
        chart=next(c for c in charts if c['frame']==t//4)
        bias=(np.array(chart['e1'])-chart['e0'])*[0.,1.,.5,1.3][t%4]
        X,loss,points,types,n,trimmed=trial(x,i,s,bias)
        q=np.ascontiguousarray(X.copy());I=np.tile(i,(len(q),1));S=np.full(len(q),s,np.int32)
        # Release the rest of the shape to determine if the lost point was competitive.
        for nr,ng,count,penalty in [(3,4,48,.75),(6,8,35,4.),(8,14,42,100.)]:
            y,data=solver.batch(q,I,S,nr,ng,count,1.e-6,.35,penalty,.016,.98,mode=5)
        best=int(np.argmin(y))
        row=dict(row=j,B=B,z=z,lower=.35,original_slack=a['R'][j,2],roots=points.tolist(),values=loss.tolist(),
            rank=y[best],slack=data[best,27],x=q[best].tolist())
        rows.append(row);print(row,flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(source=src,results=rows),indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])

