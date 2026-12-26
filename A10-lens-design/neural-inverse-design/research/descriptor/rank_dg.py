"""DG21. Re-estimate the profiled cost after a full, finite glass change."""
from image_dg import *
def forecast(L,row,which='4a',damp=.00032,rho=.12):
    z=row['z']
    e=samples(which,5)
    if not L.available(0,e.packet):return None
    t=process_time();value=None
    try:
        P=Parameter(z,L,False,(),pivot=7)
        r,D=P.decode(P.start,True)
        if getattr(L,'engine',None):
            m,g,B,_=L.engine(L,e,7,P.P.sign[7]).work(r,True)
        else:
            Y,h,_=e.real(r,True)
            m=view(Y,e,L.beta,L)
            g,B=constraints(r,h,True,L,P.P.pivot,P.P.sign[7],Y[0])
        a=m[:,0];J=m[:,1:]@D
        B=B@D
        R=J.T@J;b=J.T@a;lo=P.offset-P.box@P.start
        R.flat[::len(b)+1]+=damp*damp
        step=substep(R,b,P.C,lo,B,g,rho)
        err=a+J@step
        fit=err@err+penalty(g+B@step,rho)
        value=dict(pred=fit+damp*damp*(step@step),pure_pred=fit,norm=np.linalg.norm(step),
                   initial=a@a+penalty(g,rho))
    except (ArithmeticError,ValueError,np.linalg.LinAlgError):pass
    L.charge(0,e.packet,dict(stage='forecast',which=which,ids=row['ids'],forecast=value,spent_cpu=process_time()-t))
    return value
def shortlist_full(L,C,g,seen,idx,how,number,weights=WEIGHTS,groups=2200):
    rows=[];taken=set(seen)
    for j in range(min(3,number)):
        d,t=weights[(idx+j)%len(weights)]
        k=(number+2)//3 if number>2 else 1
        mode=how if g is not None or how!='single' else 'elastic'
        a=prices(L,C,taken,d,t,g,how=mode,keep=k,k=max(6,k+3),rounds=2,maxgroups=groups)
        for r in a:
            sid=key(r['ids'])
            if sid in taken:continue
            rows.append(r);taken.add(sid)
            if len(rows)>=number:break
        if len(rows)>=number:break
    return rows
def race(L,v,*,strategy='elastic',which='5c',batch=6,steps=20,after=3,
         weights=WEIGHTS,screen='4a',discount=.00035,deep=1,limit=0.,hold=1,firstn=None,finish=True):
    if v is None:return
    seen=set();C=None;offset=0;idle=0
    for loop in range(after+1):
        if not L.available(1900,1400):break
        known=L.best is not None
        g=L.best['ids'] if known else None
        z=L.best['z'] if known else v
        if C is None:
            C=local_model(L,z,which)
            offset=0
        if C is None:break
        rows=shortlist_full(L,C,g,seen,offset,strategy,batch,weights)
        offset+=2
        if not rows:continue
        if batch>1:
            a=[]
            for row in rows:
                if not L.available(900,1100):break
                est=forecast(L,row,which=screen,damp=discount)
                if est is None:continue
                row.update(est)
                a.append(row)
            rows=sorted(a,key=lambda r:r['pred'])
        if not rows:continue
        if known and limit and batch>1 and rows[0]['pred']>(1.+limit)*L.best['selected']:
            idle+=1
            if idle>=hold:break
            for t in rows:seen.add(key(t['ids']))
            continue
        accepted=False
        for row in rows[:deep]:
            ids=row['ids'];seen.add(key(ids))
            n=steps if known or not firstn else firstn
            if try_one(L,row['z'],ids,n,which,mu=.002):
                accepted=True;C=None;idle=0;break
        if not accepted:idle+=1
        if idle>=hold:break
    if finish and L.best is not None and L.available(900,500):
        try_one(L,L.best['z'],L.best['ids'],30,'7b',9,.0008,True,'polish')
def racer(z,f,guard,cap=Cap(53000,34000,4.),beta=.07,lat=.6,shop=None,start_beta=.02,start_lat=0.,alpha=0.,
          steps=60,lsteps=23,first='5c',unlock=RELAX,scale=.5,**kw):
    return image(z,f,guard,cap,beta,lat,shop,start_beta,start_lat,alpha,steps=steps,lsteps=lsteps,first=first,
                 unlock=unlock,scale=scale,commit=lambda L,v:race(L,v,**kw))
def pilot():
    root=DATA/'DG21';guard=Guard(root)
    params=list(product([None,LOOSE,MILD,FULL],[0.,.08],[1,5,9],[(44,15),(64,23), (78,31)]))
    z,_=templ((1,-1),True)
    for j,(shop,alpha,batch,(n,m)) in enumerate(params):
        p=root/f'trial_{j}.json'
        if p.exists():continue
        out=racer(z,CODE_F,guard,shop=shop,
                  alpha=alpha,batch=batch,steps=n,lsteps=m,firstn=26)
        out.update(n=n,m=m,batch=batch)
        save(p,out);guard.tick(j+1,len(params));show(j,out)
    export(root)
if __name__=='__main__':pilot()
