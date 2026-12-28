"""Predictor, active-contact corrector for an OTF-preserving spectral lift."""
from x4trail import *
from x4wave import optical
from scipy.optimize import nnls

def track(task,x,target,n=4,m=5,start=.22,maxiter=84):
    free=feasible_vars(x,task.slot);scale=S[free]
    x0=x.copy();vec=target-x
    assert max(abs(vec[:35]))==0
    os.environ['WIDE_DISCRETE']='0'
    task.extras=tuple(sorted(set(np.arange(1.,30.1,1.))-set(task.fields)))
    energy(task,256,5,4)
    r,g,_=observe(x,task,n,m)
    frac=0.;dt=start;lm=1.e-5;counts=1;end=0
    history=[]
    for i in range(maxiter):
        initial=loss(r)
        span=min(dt,1.-frac)
        v=span*vec
        base=r.v+r.j@v;cons=g.v+g.j@v
        J=r.j[:,free];C=g.j[:,free]
        d,du=qp(base,J,cons,C,lm,scale)
        step=max(abs(d)/scale)
        if step>.54:
            if span>.025:dt*=.55
            else:lm*=2.5
            if lm>.1:break
            continue
        approx=base+J@d;pred=float(approx@approx/8.)
        rho=1.e-5+np.minimum(.4,.55*du)
        old=initial+np.maximum(-g.v,0.)@rho
        y=x.copy();y[free]+=d;y[35:]=x0[35:]+(frac+span)*vec[35:]
        counts+=1
        try:
            q,h,_=observe(y,task,n,m)
        except (ValueError,ArithmeticError,AssertionError):
            if span>2.e-3:dt*=.5
            else:lm*=5.
            if lm>.1:break
            continue
        def merit(q,h):return loss(q)+np.maximum(-h.v,0.)@rho
        value=merit(q,h);soc=0
        if value>pred+1.e-6 or min(h.v)<-1.e-4:
            for _ in range(2):
                delta,_=qp(q.v-approx,q.j[:,free],h.v,h.j[:,free],max(5.e-7,.3*lm),scale)
                if max(abs(delta)/scale)>max(.5*step,.08):break
                y1=y.copy();y1[free]+=delta
                counts+=1
                try:q1,h1,_=observe(y1,task,n,m)
                except (ValueError,ArithmeticError,AssertionError):break
                cur=merit(q1,h1)
                if cur>value+2.e-8:break
                y,q,h,value=y1,q1,h1,cur;soc+=1
                if cur<pred+4.e-6 and min(h.v)>-2.e-4:break
        if span:
            travel_ok=value<max(pred+6.e-5,old+.00010) and h.v.min()>-.012
            if not travel_ok:
                dt*=.49
                if dt<5.e-4:break
                continue
            if value<pred+1.e-5:
                dt=min(start*1.5,dt*1.32);lm=max(8.e-7,lm*.80)
            else:lm=min(1.e-3,lm*1.3)
        else:
            end+=1
            if value>=old:
                lm*=5.
                if lm>.12 or end>=23 or step<5.e-6:break
                continue
            lm=np.clip(lm*(.4 if old-value>.5*(old-pred)else 2.),2.e-11,.1)
        x,r,g=y,q,h
        frac=min(1.,frac+span)
        history.append([frac,float(loss(r)),float(min(g.v)),float(step),float(pred),float(value),soc])
        if not span and (step<5.e-6 or end>=22):break
    return x,dict(fraction=frac,iterations=i+1,evaluations=counts,history=history,loss=loss(r),slack=float(min(g.v)))

def run(menu,prefix,indices):
    p=np.load('models/'+menu+'.npz')
    ref=str(p['ref'])
    x,I,task=initialize(ref)
    x[:59]=p['base']
    for j in map(int,indices.split(',')):
        tag=prefix+('n'if j<0 else str(j))
        assert tag.startswith('x4')
        if Path('runs/'+tag+'_carry.json').exists():continue
        idx=p['I'][j] if j>=0 else np.load('models/'+str(p['source'])+'.npz')['closest']
        if (idx==grey).sum()!=1:continue
        target=x.copy()
        target[35:]=np.r_[coords[idx].ravel(),alpha[idx].ravel()]
        t0=time.monotonic()
        y,stats=track(task,x,target)
        if stats['fraction']>.9999999:
            z=transfer(y[:33],W,G[idx])
            nominal=optical(z,idx,task.slot,*y[33:35])
            try:
                d=mtf(nominal,128)
                stats.update(score128=d['score'][0],T_min=float(np.min(d['absorption_only_transmission'])))
                save(tag,z,idx,task.slot,*y[33:35])
            except (ArithmeticError,ValueError)as ex:stats.update(error=str(ex)[:80])
        stats.update(ref=ref,menu=menu,proposal=j,seconds=time.monotonic()-t0,ids=[names[k]for k in idx])
        print(tag,round(stats['fraction'],4),stats.get('score128'),stats.get('T_min'),stats['evaluations'],round(stats['seconds'],2),flush=True)
        Path('runs/'+tag+'_carry.json').write_text(json.dumps(stats,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

