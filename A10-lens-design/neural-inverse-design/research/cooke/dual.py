"""Exact primal and dual witnesses for the *linearized, stored* C17 subproblems."""
from flint import fmpq as Q,fmpq_mat as M,arb as A,ctx
from common import BASE,read,save
from cubic_bound import must

def decode(y):return Q(*float(y).as_integer_ratio())
def verify(local):
    I=[i for i,t in enumerate(local['weights_R']) if t>1.e-7]
    J=[i for i,t in enumerate(local['weights_C']) if t>1.e-7]
    B=[[decode(x) for x in row] for row in local['B']]
    C=[[decode(x) for x in row] for row in local['C']]
    b=B[I[0]]
    E=M([[a-t for a,t in zip(B[i],b)] for i in I[1:]]+[C[j] for j in J])
    v=M([b]).transpose()
    z=-(E*E.transpose()).solve(E*v)
    p=v+E.transpose()*z
    l=[z[k,0] for k in range(len(I)-1)]
    l=[1-sum(l)]+l
    nu=[z[k+len(I)-1,0] for k in range(len(J))]
    d=(p.transpose()*p)[0,0]
    must(d>0 and min(l+nu)>=0 and sum(l)==1,'dual signs')
    must(all(g[0]>=d for g in (M(B)*p).tolist()),'all RMS floors')
    must(all(g[0]>=0 for g in (M(C)*p).tolist()),'all side constraints')
    return dict(index_R=I,index_C=J,lambda_R=list(map(str,l)),nu_C=list(map(str,nu)),
         numerator=[str(g[0]) for g in p.tolist()],optimum_squared=str(d),optimum_pct=A(d).sqrt().str(25))
if __name__=='__main__':
    ctx.prec=224
    folder=BASE/'data/C17'
    data={}
    for n in ('light','joint','high','protected','flux'):
        val=verify(read(folder/f'{n}.json')['local'])
        print(n,val['optimum_pct'])
        data[n]=val
    save(folder/'dual.json',data)
