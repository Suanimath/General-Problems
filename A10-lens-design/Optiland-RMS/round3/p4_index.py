"""Full nonlinear ray retracing of raw-index displacements, with active-set changes."""
from p4_cone import *
from p4_switch import Switch
import p4_anchor as pa
import q4_core as qc
from q4_tune import tune,CPU
from f4_kkt import S,T,ALL
from p4_path import hop
from p4_joint import Joint,plain

@lru_cache(8)
def trace(k):
    return CPU(qc.read('models/f4c.json'),k)
def seed(p,dn,dz):
    v=p['x'].copy();v[1:26]+=np.asarray(S)*dz
    z=np.r_[v[:23],p['cfg']['z'][23],v[23]]
    return qc.pack(z,(p['x'][26:]+dn).reshape(6,3))
def endpoint(x,tag=None,precise=True):
    z,g=qc.unpack(x)
    c=qc.read('models/f4c.json')
    c['z']=z.tolist()
    b=Joint(c)
    limits=pa.Local(c,list(range(27))).target()
    b.glass=g.astype(T)
    a=np.r_[b.origin,b.glass.ravel()]
    # Follow the exact ray/constraint Newton step when close enough.
    if precise:
        try:
            a,mu,ac,v=pa.polish(b,a.copy(),limits)
            az=v[1+ac,1:26]
            kkt=norm(v[0,1:26]-mu@az)
            certified=bool(min(mu)>0 and kkt<5.e-9 and min(v[1:28,0]-limits)>-1.e-9)
            if certified:
                result=dict(M=float(v[0,0]),kkt=kkt,multipliers=plain(mu),active=ac.tolist(),min_slack=float(min(v[1:28,0]-limits)),
                      max_comp=float(max(abs(mu*(v[ac+1,0]-limits[ac])))),polished=True)
                zz=np.r_[a[:23],z[23],a[23]].astype(float)
                return qc.pack(zz,g),result
        except (ValueError,AssertionError,np.linalg.LinAlgError):pass
    v=b.matrix(np.r_[b.origin,b.glass.ravel()])
    return x,dict(M=float(v[0,0]),min_slack=float(min(v[1:28,0]-limits)),polished=False)


def real(p,dn,sw=None,precise=True,profile=False):
    t0=time.monotonic()
    if sw is None:sw=Switch(p)
    result=sw.compute(dn,inspect=True)
    info,dz=result[:2]
    ok=np.isfinite(dz).all()
    M0=float(p['f'])
    rec=dict(M0=M0,raw=float(dn@(p['r']+.5*p['R']@dn)),switched=bool(ok),d_norm=norm(dn))
    if ok:
        rec.update(estimate=float(info[1]),event=int(info[6]),final_flags=int(info[7]),
          predicted_step=float(info[3]),pred_min_mu=float(info[4]),first_slack=float(info[5]),error=info[9:13].tolist(),
          contacts=np.flatnonzero(result[2]>1.e-14).tolist(),prices=result[2].tolist(),edge_9=float(info[14]),
          center_5=float(info[13]),footprint=int(info[-1]))
    else:dz=p['Z']@dn
    x0=seed(p,np.zeros(18),np.zeros(25))
    goal=p['x'][26:]+dn
    X=seed(p,dn,dz)
    stages=[]
    starts=[]
    if max(abs(dz))<2.1 and trace(7)(X,1,5) is not None:starts.append(('schur',X))
    if not starts or profile or max(abs(dz))>.015:
        z=x0.copy()
        count=min(24,max(1,int(np.ceil(max(abs(dz))/.23)),int(np.ceil(norm(dn)/.006))))
        for t in np.linspace(1./count,1.,count):
            target=qc.coord((p['x'][26:]+dn*t).reshape(6,3)).ravel()
            z=hop(z,target,trace(7),8.)
            if z is None:break
            if t<1.:z,_=tune(z,trace(7),w=7.,steps=14,damping=.00013,it=4)
        if z is not None:starts.append(('path',z))
    if not starts:starts.append(('optical',np.r_[x0[:25],qc.coord(goal.reshape(6,3)).ravel()]))
    best=np.inf;candidate=None
    for code,v in starts:
        for k,w,steps,reg in [(7,9.,37,.0001),(13,50.,34,2.e-5),(14,650.,25,8.e-7)]:
            v,err=tune(v,trace(k),w=w,steps=steps,damping=reg,it=5)
            if err>.75:break
        stages.append([code,float(err)])
        if err<min(best,.75):best=err;candidate=v

    rec['starts']=stages
    if candidate is None:return None,rec
    try:y,end=endpoint(candidate,precise=precise)
    except ValueError:return None,rec
    rec.update(end)
    rec.update(gain=M0-end['M'],rms_um=25.*np.sqrt(end['M']),elapsed=time.monotonic()-t0)
    if ok and abs(info[1])>1.e-16:rec['ratio']=(end['M']-M0)/info[1]
    assert max(abs(qc.unpack(y)[1].ravel()-goal))<5.e-12
    return y,rec

def audit(key,src,dst):
    p=load_anchor(key);t0=time.monotonic()
    sw=Switch(p)
    table=json.loads(Path('runs/'+src+'_trust.json').read_bytes())
    rows={};sol=[];steps=[]
    for name,info in table.items():
        v=np.array(info['dn'])
        if info['critical']:
            A,b=facets(p['x'][26:])
            eligible=(b>2.e-12)&(A@v>0.)
            lim=float(min(b[eligible]/(A@v)[eligible]))
            for factor in [-1.,1.]:
                w=v*factor
                if max(A[b<=2.e-12]@w)>1.e-7:continue
                for step in [min(.000003,.4*lim),min(.00003,.90*lim)]:
                    y,rec=real(p,w*step,sw,True)
                    rec['max_straight_norm']=lim
                    rows['critical_'+str(step)]=rec
                    print('critical',lim,step,rec.get('gain'),rec.get('raw'),rec.get('ratio'),rec.get('kkt'),flush=True)
            continue
        y,rec=real(p,v,sw,True,True)
        rows[name]=rec
        if y is not None:steps.append(float(name));sol.append(y)
        np.savez('models/'+dst+'.npz',x=sol,rho=steps,key=key)
        save('runs/'+dst+'.json',rows)
        print('case',name,rec.get('rms_um'),rec.get('gain'),rec.get('ratio'),rec.get('min_slack'),rec.get('kkt'),rec.get('final_flags'),time.monotonic()-t0,flush=True)
if __name__=='__main__'and sys.argv[1]=='audit':audit(*sys.argv[2:])

