"""Dense single-core reoptimization with retained nonlocal profile constraints.

The rows are estimates from the native ray tracer. No candidate is marked
eligible by this script. The locked judge alone determines eligibility.
"""
from far_chart import *
from scipy.optimize import minimize

def distortion(a,n,m,angles):
    # Both allowed front stops have the chief ray at the first vertex.
    rad=np.deg2rad(angles)
    v=np.sin(rad);w=np.cos(rad);y=np.zeros_like(v)
    for j,k in enumerate((1./n,n,1./m,m)):
        c=a[j]
        b=w-c*y*v
        inc=np.sqrt(np.maximum(1.e-14,b*b-c*c*y*y))
        L=c*y*y/np.maximum(1.e-14,b+inc)
        H=L*w
        y=y+v*L
        d=np.sqrt(np.maximum(1.e-14,1.-k*k*(1.-inc*inc)))-k*inc
        v=k*v-c*y*d;w=k*w+(1.-c*H)*d
        y=y+(a[j+4]-H)*v/np.maximum(w,1.e-10)
    return y/(a[9]*np.tan(rad))-1.

def family(k,a,n,bend):
    c=a[:4];t,g,d=a[4:7];p,r=a[14:16]
    if k==0:return [-.1]
    if k in (1,2,3):return [([0.,151.,246.,480.][k]-t)*.001]
    if k in (4,5,6):return [([8.,24.,48.][k-4]-g)*.003]
    if k==7:return [(78.-d)*.002]
    if k==8:return (1.e-5-c*bend).tolist()
    if k==9:return [-p-.008]
    if k==10:return [r-.0075]
    if k==11:return [.02*(.78-SIN*abs(1.+t*c[1]))]
    if k==12:return [.02*(.45+c[0]*t*(n-1.)/n)]
    raise ValueError(k)

def refine(x,i,s,k,gridid,it,bend,strict=False):
    x=x.copy();x[-1]=F-100.
    scale=np.r_[1.,1.,1.,max(.4,x[3]*.09),max(.15,x[4]*.17),max(.4,x[5]*.08),.45]
    indices=np.arange(7)
    def expand(u):
        z=x.copy();z[indices]+=scale*u
        return z
    dense=os.getenv('FAR_DENSE','0')=='1'
    angles=np.arange(1,49)*.0625
    count=NC+len(family(k,np.zeros(16),N[i[0]],bend))+(len(angles) if dense else 0)
    def calc(u):
        r,a=evalcpu(expand(u),i,s,gridid,.000025)
        extra=np.array(family(k,a,N[i[0]],bend))
        if strict:
            if s==10:r[-2]+=2.e-5
            if k==3:extra[0]+=1.e-6
        if dense:
            d=abs(distortion(a,*N[i],angles))-.004991 if a[9]>0 else np.ones(len(angles))
            return np.r_[r,extra,d]
        return np.r_[r,extra]
    @lru_cache(maxsize=3)
    def state(code):return calc(np.frombuffer(code,dtype=np.float64))
    @lru_cache(maxsize=3)
    def jac(code):
        u=np.frombuffer(code,dtype=np.float64);h=1.8e-6
        return np.column_stack([(calc(u+y)-calc(u-y))/(2.*h)for y in h*np.eye(7)])
    def value(u):
        r=state(u.tobytes())[:-count]
        return 1.e6*(r@r)
    def grad(u):return (state(u.tobytes())[:-count]@jac(u.tobytes())[:-count])*2.e6
    def cons(u):return -state(u.tobytes())[-count:]*100.
    def derivative(u):return -jac(u.tobytes())[-count:]*100.
    sol=minimize(value,np.zeros(7),jac=grad,method='SLSQP',bounds=[(-3.,3.)]*7,
        constraints=[dict(type='ineq',fun=cons,jac=derivative)],options=dict(ftol=1.e-11,maxiter=it))
    return expand(sol.x),sol.nit

def run(label,n,keys):
    assert label.startswith('far_') and all(k.startswith('far_')for k in keys)
    bank={};results=[];fail=[]
    for key in keys:
        with np.load('models/'+key+'_bounds.npz') as data:
            z,i,s,c,b=[data[k]for k in ('z','i','s','c','band')]
            for j in data['selected']:
                bank.setdefault(int(b[j]),[]).append((float(c[j]),key,int(j),z[j],i[j],int(s[j])))
    for k,seed in sorted(bank.items()):
        if 'FAR_GROUP'in os.environ and int(os.environ['FAR_GROUP'])!=k:continue
        # FAR_STRICT=0 only replays the exploratory penalty runs, including
        # a rejected flat stop. New searches enforce the orientation margin.
        strict=os.getenv('FAR_STRICT','1')=='1'
        taken=set();entries=[]
        for cost,key,j,z,i,s in sorted(seed,key=lambda a:a[0]):
            if tuple(i) in taken:continue
            taken.add(tuple(i))
            v,h,a=measure(z,i,s,3,0.)
            skew=np.where(a[[0,0,2,2]]>0,1.,-1.)
            if s==10:skew[:2]=1.
            if h>.015:continue
            nit=[]
            for g,r in ((2,60),(3,27),(4,15)):
                z,it=refine(z,i,s,k,g,r,skew,strict)
                nit.append(it)
                v,h,a=measure(z,i,s,4,0.)
                if h>.01:break
            u,h,a=measure(z,i,s,5,0.)
            worst=max(family(k,a,N[i[0]],skew))
            if os.getenv('FAR_DENSE','0')=='1' and a[9]>0.:
                worst=max(worst,np.max(abs(distortion(a,*N[i],np.arange(1,3001)*.001)))-.005)
            row=dict(group=k,source=key,source_row=j,materials=[names[x]for x in i],iterations=nit,
                     rms_um=float(u),loss=float((u/20.)**2),violation=float(h),profile_violation=float(worst),
                     state=a.tolist(),slot=s)
            if max(h,worst)>1.e-8 or pnorm(a)>.999995 or not np.isfinite(u) or (strict and s==10 and a[0]<=0.):
                fail.append(row)
            else:entries.append((u,z,i,s,row))
            if len(taken)>=n:break
        if entries:
            u,z,i,s,row=min(entries,key=lambda a:a[0]);key=label+'_'+str(k)
            save(key,z,i,s,5,0.)
            row.update(key=key,feasible=len(entries))
            results.append(row)
            print('group',k,'native',round(u,9),'score',row['loss'],'shape',np.round(row['state'][4:8],4),
                  'power',np.round(row['state'][14:16],7),flush=True)
        else:print('group',k,'no feasible result',len(taken),flush=True)
    doc=dict(count=len(results),source=keys,distinct_budget=n,rows=results,unresolved=fail)
    Path('runs/'+label+'_profiles.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')

def pnorm(a):
    return max(abs(a[0])*a[12],abs(a[1])*a[12],abs(a[2])*a[13],abs(a[3])*a[13])
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),sys.argv[3:])
