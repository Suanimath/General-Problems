"""Attach finite-ray QJ transfer and the field centroid reduction to every
regular material curve. The number of branches retained for later resolution
is recorded separately from interval proofs at the current cutoff."""
from r3_tube import *
from r3_branch import floors


def beam_source():
    path=Path('r3_branch.cu').read_text()
    raw=Path('r3_focal.cu').read_text()
    write=raw[raw.index('DX void writejet'):raw.index('extern "C"')]
    red=raw[raw.index('    __shared__ double buf[44][64]'):]
    # D.init implements the curvature/length chart. The ray recurrence and
    # centred sums thereafter match the single-curve implementation.
    light=path[path.index('    __device__ bool ray'):path.index('extern "C"')]
    light=light.replace('G[3+k]','this->m[k]').replace('G[k]','this->n[k]')
    start="""struct SpectrumCurve: Telescope {\n"""+light+write+"""
extern "C" __global__ void beams(const double*coeff,const int*pairs,const double*glass,
    const double*focus,const int*ids,const double*range,const double*rootplane,
    int N,const double*nodes,const double*angles,double*out){
    int i=blockIdx.x/3,j=blockIdx.x%3,t=threadIdx.x;
    if(i>=N)return;
    int local=ids[i];
    SpectrumCurve D;
    bool ok=D.init(coeff+38*local,glass,pairs+2*local,loadI(focus),loadI(range+2*i),loadI(rootplane));
"""
    return start+path[path.index('    I sa=loadI(angles'):]+red


def moments(work,i,x):
    model=work.mod;fn=model.mod.get_function('beams')
    out=cp.empty((len(i),3,3,3,2))
    for j in range(0,len(i),256):
        k=min(len(i)-j,256)
        fn((3*k,),(64,),(model.coef,model.pairs,model.index,model.f,i[j:],x[j:],work.base,np.int32(k),
                      work.nodes,work.angles,out[j:]))
        pace(cp)
    return floors(out.get())


def run(key,depth,mode='_axis',dest='_field',pilot=1):
    t0=time.monotonic()
    path='runs/r3'+key+dest
    obj=Stage(key,mode,extra=beam_source(),pilot=pilot)
    i,x=obj.idx,obj.x
    rows=[]
    for k in range(depth+1):
        if not len(i):break
        if k:i,x=split(i,x)
        n=len(i)
        ax=obj.axial(i,x) if k else cp.zeros(len(i),dtype=cp.int32)
        i,x=i[ax==0],x[ax==0]
        # Exact response and original pair already covered separately in
        # r3_leaf.py and r3_branch.py. Leave it out of the alternative proof.
        if key=='actual' and dest!='_smoke':
            other=~obj.refmask[i]
            i,x=i[other],x[other]
        before=len(i)
        if not before:
            rows.append([k,n,0,0,0]);break
        lb=moments(obj,i,x)
        keep=cp.asarray(lb<=obj.threshold)
        i,x=i[keep],x[keep]
        num=int(cp.unique(i).size)if len(i)else 0
        rows.append([k,n,before,len(i),num])
        print('level',k,'new',n,'axis',before,'kept',len(i),num,'zero',int((lb==0).sum()),
              'time',round(time.monotonic()-t0,1))
        if len(i)>45000 or time.monotonic()-t0>850:break
    obj.save(path,i,x,rows,t0)


if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),*sys.argv[3:5],**(
    dict(pilot=int(sys.argv[5])) if len(sys.argv)>5 else {}))
