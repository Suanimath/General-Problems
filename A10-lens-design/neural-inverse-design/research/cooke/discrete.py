"""C10. Exact uniform-on-rays moments including aliasing of high angular harmonics."""
from math import comb
from flint import fmpq as Q,fmpq_mat as M,ctx
from common import Guard,BASE,save,read
from cubic_bound import must,moment
from highrule import use
from time import perf_counter
def empirical(i,j):
    if j%2:return Q(0)
    k=j//2
    result=Q(0)
    for m,s in enumerate((Q(4,25),Q(49,100),Q(81,100),Q(1)),2):
        a=comb(2*k,k)+2*sum(comb(2*k,k-h*m) for h in range(1,k//m+1))
        result+=s**(i+k)*(1+Q(m*a,4**k))
    return result/18

def gram(d,measure=empirical):
    poly=[(i,j) for j in range(d+1) for i in range(d+1-j)]
    return M([[measure(i+a,j+b) for i,j in poly] for a,b in poly])
def main():
    guard=Guard(BASE/'data/C10')
    ctx.prec=576
    t=perf_counter()
    must(all(18*empirical(i,j)==moment(i,j) for j in range(6) for i in range(6-j)),'degree 5 mismatch')
    seed=BASE/'data/C07/fits/public6_6-2-0.json'
    cert=use(seed,empirical)
    g=gram(3)
    must(g.rank()==10==cert['rays'],'sixth degree rank')
    print(g.rank(),cert['ratio'],cert['max_float_error'])
    save(BASE/'data/C10/six.json',dict(certificate=cert,gram_det=str(g.det()),seconds=perf_counter()-t))
    guard.tick(1,1,True)
if __name__=='__main__':main()
