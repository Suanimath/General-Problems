"""Local coordinates from exact coefficients on the surviving material
components, to avoid cancellation near nearly singular inverse equations.
Every interval is either rejected by a necessary condition or passed on."""
from r3_spectrum import *
from r2_path import Interval,box
from base import names
from functools import lru_cache
import hashlib


def merge(pairs,limits):
    rows=np.lexsort((limits[:,0],pairs[:,1],pairs[:,0]))
    chunks=[]
    for k in rows:
        i,j=pairs[k];l,h=limits[k]
        if chunks and chunks[-1][:2]==[i,j] and chunks[-1][-1]==l:chunks[-1][-1]=h
        else:chunks.append([i,j,l,h])
    return np.array([x[:2]for x in chunks],dtype=np.int32),np.array([x[2:]for x in chunks])


def centre(q,c):
    if len(q)==3:
        a,b,d=q[0],2*(q[1]-q[0]),q[0]+q[2]-2*q[1]
    else:a,b,d=q[0],q[1]-q[0],Q(0)
    return [bracket(v).pair()for v in [a+c*(b+c*d),b+2*c*d,d]]


def curves(key,prev):
    inp='runs/r3'+key+prev+'.npz'
    data=np.load(inp)
    pp,limits=merge(data['pairs'],data['boxes'])
    print('merge',len(data['pairs']),len(pp))
    tab=np.load('runs/r3_'+key+'_inputs.npz')
    assert np.array_equal(tab['unique'],unique) and np.array_equal(tab['table'],G[unique])
    _,_,A,F,f=target(Q(0) if key=='actual' else Q(1))
    c=limits.mean(axis=1)
    @lru_cache(None)
    def spec(k):
        return [Q(q)for q in G[unique[k]]]
    @lru_cache(None)
    def forms(i,j):return make(spec(i),spec(j),A,F)
    coeff=[]
    for p,z in zip(pp,c):
        q=forms(*p)
        coeff.append([centre(row,Q(z))for row in q])
    order=tab['ab']
    sign=2.*(order[pp[:,0]]>order[pp[:,1]])-1.
    return pp,c,limits,np.asarray(coeff),sign,bracket(f)


def gate(p,c,coeff,sign,f,idx,xx,details=False):
    dt=Interval(xx[:,0],xx[:,1])-c[idx]
    b=coeff[idx]
    Z0=Interval(b[...,0],b[...,1])
    curve=Z0[:,:,0]+dt[:,None]*(Z0[:,:,1]+dt[:,None]*Z0[:,:,2])
    M,H,J,E,Z,T,B,Y=[curve[:,j]for j in range(8)]
    n,m=G[unique[p[idx]],1].T
    X=Interval(xx[:,0],xx[:,1]);r=1.-X
    C=T*Y+(T-Y)*B;V=X*E*Y
    e=T*E
    codes=np.zeros(len(idx),dtype=np.int16)
    def reject(k,mask):
        codes[(codes==0)&mask]=k
    reject(1,(M*e).h<0.)
    reject(2,(C*e).h<0.)
    reject(3,((T*n-B)*E*sign[idx]).h<0.)
    reject(4,((r*Z-J*E+(box(m)-1.)/m*Z*J)*E*sign[idx]).l>0.)
    reject(5,((X*E*Y.square()*f-2.*T*C)*T*C).h<0.)
    reject(6,(V*C).h<0.)
    reject(7,(V.square().h<(6.25*C/f).square().l)|(V.square().h<(6.25*B*T/f).square().l))
    reject(8,((M.h<0.)|(M.l>0.))&(C.square().h<(.052*(C+B*Y)).square().l))
    reject(9,(.052*Y).square().l>((box(n)+.052)*T).square().h)
    if details:return codes,(X,r,M,H,J,E,Z,T,B,Y,C,V)
    return codes


def run(key,depth=15,prev='_field'):
    t0=time.monotonic()
    p,c,x,coef,sign,f=curves(key,prev)
    t1=time.monotonic()
    i=np.arange(len(p));rows=[]
    print('tables',t1-t0)
    for k in range(depth+1):
        if not len(i):break
        if k:
            m=x.mean(axis=1)
            x=np.vstack((np.column_stack((x[:,0],m)),np.column_stack((m,x[:,1]))))
            i=np.tile(i,2)
        codes=gate(p,c,coef,sign,f,i,x)
        h=np.bincount(codes,minlength=10).tolist()
        x=x[codes==0];i=i[codes==0]
        n=len(np.unique(p[i],axis=0))
        print('cycle',k,'count',len(i),'pairs',n,'codes',h)
        rows.append([k,len(i),n,h])
        if len(i)>25000 or (k>=6 and len(i)>4000):break
    base='runs/r3'+key+'_resolve'
    np.savez_compressed(base+'.npz',pairs=p[i],boxes=x,groups=i,p=p,centre=c,coef=coef)
    end=dict(components=len(p),log=rows,left=len(i),names=[[names[unique[j]]for j in v]for v in np.unique(p[i],axis=0)],
             seconds=time.monotonic()-t0)
    Path(base+'.json').write_text(json.dumps(end,indent=2)+'\n')


if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
