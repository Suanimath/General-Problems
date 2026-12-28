"""Optimize catalogue assignments selected on offset bending profiles.

Use a curvature coordinate independent of power transport in the material
lift. Thus the constrained scalar in this search is a d-line surface power,
not curvature after material exchange. The full shape is released afterward.
"""
from f4_contacts import *
import contextlib,io
def projected(M,face,reg,penalty):
    r,s,J,A,a=M
    k=N-2
    B=J[:,:k];D=J[:,k:]
    C=A[a,:k];E=A[a,k:]
    regu=reg*np.eye(k);regu[face-1,face-1]+=1.e3
    L=np.block([[B.T@B+regu,-C.T],[-C,-np.eye(len(a))/penalty]])
    Y=np.linalg.solve(L,np.vstack((-B.T@D,E)))[:k]
    P=D+B@Y
    T=E+C@Y
    grad=2*r@P
    R=P.T@P+Y.T@regu@Y+penalty*T.T@T
    return Y,grad,R
def design_set(label='f4bend',dest='f4bgA',limit='200'):
    record=json.loads(Path('runs/'+label+'.json').read_text())
    samples=np.load('runs/'+label+'.npz')['x']
    key=record['key'];b,x0=geometry(key);I,d=deltas(b)
    bank=[];source=[]
    for j,p in enumerate(record['records']):
        k=p['face'];t=abs(p['demand'])
        if t not in ([.035,.1,.2,.34]if k==5 else [.1,.2,.34,.52,.8]):continue
        if abs(p['actual']-p['demand'])>.001 or p['profile']['rms']>.28:continue
        x=samples[j,0]
        with contextlib.redirect_stdout(io.StringIO()):
            M=get_model(b,x,(6,16))
        size=len(bank)
        for reg,penalty in [(1.e-4,1.e5),(.001,.1)]:
            Y,g,R=projected(M,k,reg,penalty)
            group=beam(I,d,g,R,64,4)
            for t,idx in enumerate(sorted(group,key=group.get)[:70]):
                vec=d[np.arange(6),np.array(idx)].reshape(-1);dx=Y@vec
                guess=group[idx]+M[0]@M[0]
                bank.append((t,guess,j,idx,dx,reg,penalty))
        print(label,j,'shape',p['demand'],'bank',len(bank)-size,'best',min(z[1]for z in bank[size:]),flush=True)
        source.append(j)
    seen={}
    for t,y,j,idx,u,reg,penalty in sorted(bank,key=lambda a:a[:2]):
        seen.setdefault(idx,(t,y,j,u,reg,penalty))
    members=list(seen)[:int(limit)]
    assert members
    rows=[]
    offset=[]
    for idx in members:
        t,y,j,u,reg,penalty=seen[idx]
        rows.append(dict(basis=j,ids=plain(idx),rank=t,estimate=float(y),reg=reg,penalty=penalty))
        offset.append(u)
    np.savez('runs/'+dest+'.npz',shifts=np.stack(offset))
    write(dest,dict(source=label,unique=len(seen),paths=source,rows=rows))
    print('total unique',len(seen),'selected',len(rows),flush=True)
def realize(label='f4bgA',first='0',last='80',letter='a'):
    record=json.loads(Path('runs/'+label+'.json').read_text())
    source=record['source']
    source_rec=json.loads(Path('runs/'+source+'.json').read_text())
    base=np.load('runs/'+source+'.npz')['x']
    b,x=geometry(source_rec['key']);initial=b.glass.copy()
    shifts=np.load('runs/'+label+'.npz')['shifts']
    rows=[];out=[];best=1.;dest=label+letter
    end=min(int(last),len(record['rows']))
    for j in range(int(first),end):
        row=record['rows'][j];j0=row['basis'];ids=np.asarray(row['ids'],int)
        g=G[ids]
        seed=retry(b,base[j0,0],initial,g,shifts[j])
        row['id']=j
        if seed is not None:
            shape,p=trial(b,seed)
            row['result']=p
            if p.get('stage')==2 and p['rms']<best:
                best=p['rms'];print('best',j,short(p),[names[u]for u in ids],flush=True)
        else:shape=np.full_like(x,np.nan)
        rows.append(row);out.append(shape)
        if j%20==19 or j+1==end:
            print('progress',j+1,end,b.count,best,flush=True)
            np.savez('runs/'+dest+'.npz',x=np.array(out))
            write(dest,dict(bank=label,key=source_rec['key'],rows=rows,evals=b.count))
if __name__=='__main__':dict(design=design_set,run=realize)[sys.argv[1]](*sys.argv[2:])
