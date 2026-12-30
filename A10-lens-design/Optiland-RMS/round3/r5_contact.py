"""Measure the numerical safety budget on the incumbent's own contact pattern."""
import f4_kkt as k
from f4_kkt import np, T, plain, json
def run(src="f4n1",key="f4n5",delta="1e-10"):
    p=np.load('runs/'+src+'_kkt.npz')
    ac=p['active'].tolist()
    x=p['x'];lam=p['lambda_final'];m=float(delta)
    assert len(ac)==7 and m>0 and not k.path(key).exists()
    M=k.Local(k.read(src),ac)
    merit,g,s,A=M.sample(x)
    print('before',merit/625,M.names,'stationarity',k.vmax(g-lam@A),flush=True)
    H1,H2,H3=(k.hessian(M,x,lam,h,(16,64),False)for h in (2.e-6,1.e-6,5.e-7))
    H=(4*H3-H2)/3
    ev,U,R=k.eiginfo(H,A)
    err=np.linalg.norm((U.T@(H-(4*H2-H1)/3)@U).astype(float),2)
    print('projected lambda_min, Richardson shift',ev[0],err,flush=True)
    assert ev[0]>err*10 and k.vmax(g-lam@A)<1.e-7
    cfg=k.setup(src,m,m,10*m)
    C=k.Local(cfg,ac)
    y,l,rows=k.primaldual(C,x.copy(),lam.copy(),H)
    z=C.eval(y);big=C.eval(y,(32,128))
    assert z[1:28,0].min()>0 and l.min()>0 and rows[-1]['stationarity_inf']<1.e-9
    # The boundary limit is diagnostic only. Never export this root.
    D=k.Local(k.setup(src,0,0,0),ac)
    D.target=lambda:np.zeros(len(ac),dtype=T)
    yz,lz,rz=k.primaldual(D,y.copy(),l.copy(),H)
    absent=D.eval(yz)
    print('before, candidate, extrapolated limit',merit/625,z[0,0]/625,absent[0,0]/625,flush=True)
    out=k.update(cfg,y,C)
    k.path(key).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    k.write(key+'_kkt',dict(key=key,source=src,initial=plain(x),source_hash=k.digest(k.path(src)),
      final_hash=k.digest(k.path(key)),final=[str(t)for t in y],coordinates_scale=plain(k.S),
      contact_names=C.names,active=ac,target=plain(C.target()),initial_multipliers=plain(lam),
      multipliers=dict(zip(C.names,plain(l))),iterations=rows,score=float(z[0,0]/625),
      dense=float(big[0,0]/625),primal_min=float(min(z[1:28,0])),slack_values=plain(z[1:28,0]),
      eval_counts=[M.steps,C.steps,D.steps],eigenvalues_at_initial=plain(ev),richardson_shift=err,
      limit_diagnostic=dict(score=float(absent[0,0]/625),iterations=rz),
      predicted_safety_cost=float((z[0,0]-absent[0,0])/625)))
    np.savez('runs/'+key+'_kkt.npz',x=y,lambda_final=l,H=H,H1=H1,H2=H2,H3=H3,
             initial=x,before=lam,values=z,active=ac)
if __name__=='__main__':run(*k.sys.argv[1:])
