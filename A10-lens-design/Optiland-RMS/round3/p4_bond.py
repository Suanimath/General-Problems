"""Six glasses with any subset of true cemented interfaces.

Bit j removes air space j, sets one common curvature before computing
the paraxial map, refracts n[j] -> n[j+1] just once and uses the largest
clear radius in the full group. An identity at the same point only keeps
the raw derivative array indexed by the original twelve face numbers.
"""
from p4_meniscus import *
import ctypes as ct,subprocess

def change(s,a,b):
    if s.count(a)!=1:raise ValueError((a,s.count(a)))
    return s.replace(a,b)
def build():
    s=Path('adjoint.cu').read_text()
    p=s[s.index('extern "C" __global__ void prepare'):s.index('extern "C" __global__ void chain')]
    p=change(p,'extern "C" __global__ void prepare(','static inline void prepare(int j,double step,int ice,')
    p=change(p,'int j=blockIdx.x*blockDim.x+threadIdx.x;','')
    p=change(p,'double p=c*','''if(i%2 && (ice&(1<<(i/2)))) d=0;
  if(i>0 && !(i%2) && (ice&(1<<(i/2-1))))c=s[i-1];
  double p=c*''')
    p=change(p,'s[43]=frac;','s[43]=ice;')
    p=p.replace('double','long double').replace('2e-7','step')
    r=s[s.index('struct V'):s.index('extern "C" __global__ void prepare')]+s[s.index('D double relative'):s.index('// Shift and weight')]
    r=change(r,'extern "C" __global__ void rays(','static inline void rays(int j,')
    r=change(r,'int j=blockIdx.x*blockDim.x+threadIdx.x;','')
    r=change(r,'return (i&1)?n:1./n;','''int ice=int(s[43]);
 if(i&1)return ice&(1<<(i/2))?n/s[27+3*(i/2)+wave]:n;
 return i && (ice&(1<<(i/2-1)))?1.:1./n;''')
    r=change(r,'dn+=dot(w,V0)*((i&1)?1.:-tau*tau);','''int ice=int(s[43]);double gt=dot(w,V0);
  if(i%2){
     if(ice&(1<<(i/2))){
         double right=s[27+3*(i/2)+wave];
         dn+=gt/right;
         g[(28+3*(i/2)+wave)*M]-=gt*tau/right;
     }else dn+=gt;
  }else if(!i||!(ice&(1<<(i/2-1))))dn-=gt*tau*tau;''')
    t=Path('q4_adj.cpp').read_text().replace('// PREPARE',p).replace('// RAYS',r)
    t=t.replace(',x,nullptr,mode',',int(cfg[6]),x,nullptr,mode')
    assert t.count('int(cfg[6]),x,nullptr,mode')==2

    t=change(t,'for(int i=0;i<12;i+=2)r[i]=r[i+1]=sqrt(max(rr[i],rr[i+1]))*cfg[4]+cfg[5];','''int ice=int(cfg[6]);
    for(int i=0,b;i<12;i=b){
        b=i+2;while(b<12 && (ice&(1<<(b/2-1))))b+=2;
        double R=sqrt(*std::max_element(rr+i,rr+b))*cfg[4]+cfg[5];
        for(int l=i;l<b;l++)r[l]=R;
    }''')
    t=change(t,'dst[3*i+2]=','''if(i%2&&(ice&(1<<(i/2))))dst[3*i]=dst[3*i+1]=1.;
        dst[3*i+2]=''')
    k=t.index('for(int i=0;i<12;i+=2){')
    j=t.index('double* out=slack',k)
    t=t[:k]+'''int ice=int(cfg[6]);
            for(int i=0,b;i<12;i=b){
                b=i+2;while(b<12 && (ice&(1<<(b/2-1))))b+=2;
                int a=std::max_element(raw+2*count+i,raw+2*count+b)-raw;
                double v=sqrt(raw[a]);
                for(int l=i;l<b;l++){r[l]=v*cfg[4]+cfg[5];dr[l]=.5*cfg[4]*q[a]/v;}
            }
            '''+t[j:]
    t=change(t,'out[3*i+2]=','''if(i%2&&(ice&(1<<(i/2))))out[3*i]=out[3*i+1]=0;
                out[3*i+2]=''')
    subprocess.run(['g++','-std=c++17','-march=native','-O3','-fno-math-errno','-fPIC','-x','c++','-shared','-o','runs/p4_bond.so','-'],input=t,text=True,check=True)

@lru_cache(1)
def lib():
    L=ct.CDLL('./runs/p4_bond.so')
    for v in ('q4raw','q4final'):
        getattr(L,v).argtypes=getattr(optlib(),v).argtypes
    return L

@lru_cache(64)
def traceBond(mask,slot,k):
    assert 0<=mask<32 and 6<=slot<18
    f=CPU(dict(cfg0,slot=int(slot)),k)
    f.cfg=np.r_[f.cfg,float(mask)];f.lib=lib()
    return f

def weld(mask):
    return np.array([2*j+1 for j in range(5)if mask&(1<<j)],int)
def union(x,mask):
    y=x.copy();m=weld(mask)
    n=20./y[25::3]
    y[12+m]=0.
    y[m+1]=y[m]*(n[m//2+1]-1)/(n[m//2]-1)
    return y


def test():
    tests=[]
    rng=np.random.default_rng(2822)
    for mask in [0,8,4,12,1,2,3,10,16,24,20,31]:
        x=union(base,mask)
        if mask!=0 and mask!=8:
            m=weld(mask)
            # Match d-line net powers when collapsing a pair with strongly different indices.
            # Smoke test alternate masks on a weak set of interfaces.
            x[:12]=base[:12]*.6
            x[0]=4.9
            x[m]=-.4
            x=union(x,mask)
        f=traceBond(mask,11,7)
        out=f(x,44,4)
        if out is None:
            print('skip',mask);continue
        R,C=(a.copy()for a in out)
        print('test',mask,np.linalg.norm(R[0]),C[0].min(),end=' ')
        v=rng.normal(size=(20,len(x)))
        v/=np.linalg.norm(v,axis=1)[:,None]
        def fn(z):
            return [a[0].copy()for a in f(z,1,4)]
        step=.000018
        dif=[[],[]]
        for u in v:
            for j,(a,b)in enumerate(zip(fn(x+step*u),fn(x-step*u))):dif[j].append((a-b)/(2*step))
        err=[np.linalg.norm(v@q[1:]-e)/np.linalg.norm(e) for e,q in zip(dif,(R,C))]
        print('error',*err)
        if mask in (0,8):
            z=unpack_fixed(x,I0)
            ref=measure(z,I0,dict(cfg0,cement=bool(mask)),14)
            dense=traceBond(mask,11,14)(x,1,5)
            print('ref',ref,abs(ref[0]-np.linalg.norm(dense[0][0])))
            assert abs(ref[0]-np.linalg.norm(dense[0][0]))<2.e-9
        assert max(err)<2.e-6
        tests.append([mask,*err])
    assert {0,4,8,12}<=set(t[0]for t in tests)
    save('runs/p4bond_slope.json',tests)
if __name__=='__main__'and sys.argv[1]=='build':
    build();test()
if __name__=='__main__'and sys.argv[1]=='test':test()


def exact(I):
    return tuple((int(i),)for i in I)
def refit(x,mask,slot,sets,phases,reg=.001,prox=None):
    m=weld(mask)
    F=lambda k:traceBond(mask,slot,k)
    out=optimize(union(x,mask),sets,phases,reg,False,prox,provider=F,omit=np.r_[m+1,12+m])
    if out is None:return None
    y,c,hist=out
    return union(y,mask),c,hist
def calc(tag):
    orders=np.r_[local_orders(),np.argsort(branches['c'])[9:65]]
    samples=[];t0=time.monotonic()
    for j in orders:
        a,I=init(j)
        if j<0:a=base
        for slot in (11,12):
            z=refit(a,8,slot,exact(I),[(4,2.,37),(7,8.,43),(13,35.,27)])
            if z is None:continue
            y,real,log=z
            if real<.195:y,real,log=refit(y,8,slot,exact(I),[(14,250.,30)])
            if real>.36:continue
            v=refit(y,8,slot,prior(I),[(7,5.,50),(13,30.,42)])
            if v is None:continue
            x,c,_=v
            samples.append((j,I,y,real,slot,x,c))
            if j<0 or len(samples)%10==0:print('probe',j,slot,real,desc(I),c,time.monotonic()-t0,flush=True)
    J,I,Y,f,slot,X,rel=map(np.asarray,zip(*samples))
    np.savez('models/'+tag+'.npz',order=J,I=I,y=Y,actual=f,slot=slot,x=X,relax=rel)
    for a in f,rel:
        j=np.argmin(a);print('min',len(f),j,a[j],J[j],slot[j],desc(I[j]),'time',time.monotonic()-t0)

if __name__=='__main__'and sys.argv[1]=='probe':calc(sys.argv[2])

