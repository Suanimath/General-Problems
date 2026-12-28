"""Search legal pupil inversions and the sign exceptions in d4_invariant."""
from d4_gpu import *
from d4_invariant import analyze
def seeds(tag='d4Rev',options='0123',passes='2',seed='1583',keep='36'):
    t=time.monotonic()
    src=Path('d4_shift.cu').read_text()
    mod=cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    fn=mod.get_function('generate')
    M=len(unique);B=262144
    gl=cp.array(G);u=cp.array(unique,dtype=cp.int32)
    n=int(keep);seed=int(seed)
    info=[];best=[];slot=[3,1,4,2,0,0]
    g=G[unique];di=(g[:,0:1]-g[:,2:3])/(g-1.)
    order=np.sign(di[:,None]-di)
    ex=np.where(np.any(order!=order[:,:,1:2],2)&(order[:,:,1]!=0))
    unusual=cp.asarray(ex[0]*M+ex[1],dtype=cp.int32)
    for kind in map(int,options):
        arms=[]
        for branch in range(4 if kind<4 else 3):
            tally=np.zeros(10,int);cases=[]
            for it in range(int(passes)):
                stream=seed+it*171
                for offset in range(0,M*M,B):
                    count=min(M*M-offset,B)
                    X=cp.empty((count,12));R=cp.empty(count)
                    code=cp.empty(count,np.int32)
                    pace(cp)
                    fn(((count+127)//128,),(128,),(gl,u,*map(np.int32,[M,stream,kind,branch,it,offset,count]),X,R,code))
                    tally+=np.bincount(code.get(),minlength=10)
                    # Top by optical merit, by F-C, by Abbe exception and by status.
                    w=cp.where(code>=4,X[:,10],1.e35)
                    special=cp.full(count,False)
                    small=unusual[(unusual>=offset)&(unusual<offset+count)]-offset
                    special[small]=True
                    for rank,val in enumerate((R,w+.003*cp.where(code>=4,cp.maximum(X[:,11]-1.,0.)**2,1.e20),
                         cp.where(special,R,1.e40),cp.where(code>=7,R,1.e40))):
                        if rank==3 and not int(cp.any(code>=7)):continue
                        sel=cp.argpartition(val,n)[:n];sel=sel[val[sel]<1.e18]

                        if not len(sel):continue
                        ix=sel.get()+offset
                        cases.append(np.column_stack([np.full(len(ix),rank),val[sel].get(),unique[ix//M],unique[ix%M],X[sel].get(),code[sel].get()]))
            print(tag,kind,branch,tally.tolist(),round(time.monotonic()-t,2),flush=True)
            info.append(dict(kind=kind,branch=branch,count=int(tally.sum()),status=tally.tolist()))
            if not cases:continue
            cases=np.vstack(cases)
            for rank in range(4):
                ix=np.flatnonzero(cases[:,0]==rank)
                sel=ix[np.argsort(cases[ix,1])[:n]]
                if len(sel):arms.append(cases[sel])
        if not arms:continue
        U=np.unique(np.vstack(arms)[:,2:],axis=0)
        I=U[:,:2].astype(int);z=U[:,2:11];D=U[:,11];fc=U[:,12]
        doc=analyze(z,G[I],True)
        err=np.max(np.abs(np.abs(doc['focus'][:,0]-doc['focus'][:,2])-fc)/(1.+fc))
        assert err<1.e-6,err
        if kind<4:
            if kind==2:
                p=z[:,3]*10./G[I[:,0],1];b=z[:,4]*10.*z[:,7]
                e=1.+p*z[:,1]*.01*(G[I[:,0],1]-1.)
                expected=-(p+b*e)/(doc['heights'][:,0]+b*doc['u'][:,1])
            else:expected=doc['shift'][:,[2,0,0,1][kind]]
            err=np.max(abs(expected-D)/(1.+D))
            assert err<1.e-6,(err,U[np.argmax(abs(expected-D)/(1.+D))])
            assert not doc['covered'].any()
        best.append(np.column_stack([np.full(len(U),kind),np.full(len(U),slot[kind]),U]))
    B=np.vstack(best)
    np.savez('models/'+tag+'.npz',z=np.ascontiguousarray(B[:,4:13]),I=B[:,2:4].astype(int),s=B[:,1].astype(int),
         kind=B[:,0].astype(int),disp=B[:,13],colour=B[:,14],cap=B[:,15],code=B[:,16])
    doc=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),seed=seed,options=options,
       passes=int(passes),source=sha256(src.encode()).hexdigest(),runs=info,unique_saved=len(B),runtime=time.monotonic()-t)
    P.joinpath(tag+'_counts.json').write_text(json.dumps(doc,indent=1)+'\n')
if __name__=='__main__':seeds(*sys.argv[1:])

