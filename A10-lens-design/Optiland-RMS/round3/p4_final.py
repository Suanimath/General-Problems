"""Polish actual-catalogue candidates with active optical inequalities.
Never export a fractional index. Outputs use the unmodified Optiland CLI.
"""
from p4_cruise import *
import f4_kkt as kk

def data(src,row):
    a=np.load('models/'+src+'.npz')
    X,I=(a['real'],a['ids'])if 'real'in a.files else (a['x'],a['I'])
    x=X[row];i=I[row]
    assert np.min(i)>=0 and max(abs(qc.inverse(x[25:].reshape(6,3))-G[i]).ravel())<1.e-10
    assert all(m in catalogue for m in i)
    return x,i
def finalize(src,name,row='0',reserve='1.e-9',gap='1.e-9',rim='1.e-8'):
    t=time.monotonic()
    assert name.startswith('f4') and not kk.path(name).exists()
    x,i=data(src,int(row))
    cfg=kk.setup('f4c',float(reserve),float(gap),float(rim))
    cfg['efl']=49.5+float(reserve);cfg['ids']=desc(i)
    cfg['z']=qc.unpack_fixed(x,i).tolist()
    print(src,name,cfg['ids'],flush=True)
    cpu=CPU(cfg,14);first=cpu(x,26,5)
    print('raw',norm(first[0][0]),'slacks',first[1][0].round(5),flush=True)
    for w in (65.,980.,6200.):
        x,score=tune(x,cpu,w,55,1.e-5,5)
    z=qc.unpack_fixed(x,i)
    cfg['z']=z.tolist()
    b=Joint(cfg)
    limits=kk.Local(cfg,list(range(27))).target()
    y=np.r_[b.origin,b.glass.ravel()]
    y,mu,ac,u=pa.polish(b,y,limits)
    print('contacts',ac,'min',min(u[1:28,0]-limits),'merit',u[0,0],flush=True)
    M=kk.Local(cfg,ac.tolist())
    x=y[:26].copy()
    lam=mu*625
    H1=kk.hessian(M,x,lam,4.e-5)
    H2=kk.hessian(M,x,lam,2.e-5)
    H=(4*H2-H1)/3
    x,l,rows=kk.primaldual(M,x,lam,H)

    info=M.eval(x);dense=M.eval(x,(32,128))
    eig=kk.eiginfo(H,info[M.ix,1:])[0]
    assert (min(info[1:28,0]-limits)>-1.e-10 and min(l)>0 and eig.min()>0)
    assert min(info[1:28,0])> -1.e-13
    out=kk.update(cfg,x,M)
    save(kk.path(name),out)
    rec=dict(key=name,source=src,row=int(row),initial=plain(y[:26]),final=[str(u)for u in x],coordinates_scale=plain(S),
         contact_names=M.names,active=ac.tolist(),target=plain(M.target()),multipliers=dict(zip(M.names,plain(l))),
         units='squared micrometres for the objective and multiplier numerators. Score = objective/625.',
         iterations=rows,score=float(info[0,0]/625),dense=float(dense[0,0]/625),elapsed=time.monotonic()-t,
         primal_min=float(min(info[1:28,0])),slack_values=plain(info[1:28,0]),eigenvalues_at_initial=plain(eig),
         final_hash=kk.digest(kk.path(name)))
    save('runs/'+name+'_kkt.json',rec)
    np.savez('runs/'+name+'_kkt.npz',x=x,lambda_final=l,H=H,H1=H1,H2=H2,initial=y[:26],before=lam,values=info,active=ac)
    print('raw score',rec['score'],rec['dense'],'RMS',out['proxy_um'],'min',rec['primal_min'],flush=True)
if __name__=='__main__':finalize(*sys.argv[1:])

