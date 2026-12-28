"""Check the contact multipliers by independently perturbing each reserve."""
from f4_kkt import *
import contextlib,io
from scipy.linalg import null_space
def spec(a):return float(np.linalg.norm(np.asarray(a,float),ord=2))
def rowmodel(model,x,lam):
    v,g,s,A=model.sample(x)
    ix=np.setdiff1d(np.arange(1,28),model.ix)
    return dict(score=float(v/625),primal_inf=vmax(s),stationarity_inf=vmax(g-lam@A),
        complementarity_inf=vmax(s*lam),dual_violation=max(0.,-float(lam.min())),
        minimum_unselected_slack=float(model.eval(x)[ix,0].min()))
class Perturbed(Local):
    def __init__(self,cfg,delta):
        self.delta=delta
        super().__init__(cfg)
    def target(self):return super().target()+self.delta
def main(key='f4c'):
    cfg=read(key);model=Local(cfg)
    src='runs/'+key+'_kkt.npz';data=np.load(src)
    x=data['x'];lam=data['lambda_final']
    obj,g,sl,A=model.sample(x)
    U=null_space(A.astype(float)).astype(T)
    print('base',rowmodel(model,x,lam),flush=True)
    # Re-estimate the full constrained Hessian in extended precision.
    sizes=[T('2.e-6'),T('1.e-6'),T('5.e-7')]
    Hs=[]
    for step in sizes:
        H=hessian(model,x,lam,step,(16,64),False)
        Hs.append(H)
        eig,*_=eiginfo(H,A)
        print('hessian',float(step),eig[0],eig[-1],flush=True)
    H0=(4*Hs[1]-Hs[0])/3
    H=(4*Hs[2]-Hs[1])/3
    eig,U,R=eiginfo(H,A)
    assert eig[0]>.004 and lam.min()>0
    diff=spec(U.T@(H0-H)@U)
    print('extrapolation',eig,'difference',diff,flush=True)
    assert diff<1.e-4
    dk=linearized(H,A,g,lam,sl)
    # No finite difference here uses an infeasible submitted design.
    sens=[];dz=[]
    for j,name in enumerate(model.names):
        e=np.zeros(len(lam),dtype=T)
        e[j]=T('1e-7') if name=='f_number'else T('1e-6')
        trial=Perturbed(cfg,e)
        with contextlib.redirect_stdout(io.StringIO()):y,l,h=primaldual(trial,x,lam,H)
        v,_,s,_=trial.sample(y)
        pred=e@lam
        change=v-obj
        item=dict(name=name,step=float(e[j]),predicted_delta_um2=float(pred),
                  measured_delta_um2=float(change),relative_error=float(abs(change/pred-1)),
                  slope_per_unit=float(change/e[j]),predicted_slope=float(lam[j]),
                  perturbed_solution=rowmodel(trial,y,l))
        print('sensitivity',name,item['predicted_slope'],item['slope_per_unit'],item['relative_error'],flush=True)
        assert l.min()>0 and vmax(s)<1e-11 and item['relative_error']<.001
        dz.append(y-x);sens.append(item)
    relaxed=Perturbed(dict(cfg,rim_scale=1.,rim_extra=0.),-model.target())
    y,l,r=primaldual(relaxed,x,lam,H)
    vr,gr,sr,Ar=relaxed.sample(y)
    assert abs(vr-obj)<1.e-10 and vr<obj
    dF=vr/625
    d0=rowmodel(model,x,lam)
    x_export=pack(cfg)
    export=rowmodel(model,x_export,lam)
    record=dict(key=key,scope='Local smooth-contact calculation only. Numerical Hessian checks, not an interval certificate.',
         reference_sha=digest(src),labels=model.names,mu2_per_reserve=plain(lam),score_per_reserve=plain(lam/625),
         objective='Squared RMS in square micrometres. M = objective / 625.',
         variables=25,active_rank=int(np.linalg.matrix_rank(A.astype(float))),matrix_singular_values=plain(np.linalg.svd(A.astype(float),compute_uv=False)),
         eigenvalues=plain(eig),step_sizes=plain(sizes),hessian_2norm_difference=diff,
         calculated=d0,rounded_variables=export,current_step_inf=vmax(dk[:N]),
         sensitivity=sens,maximum_relative_slope_error=max(t['relative_error'] for t in sens),
         contact_limit=rowmodel(relaxed,y,l),predicted_remaining_gain=float((obj-vr)/625),
         gap_to_displayed_ten_decimal_score=float(dF-T('.0000455002')),
         gap_to_half_unit_below=float(dF-T('.00004550015')))
    write(key+'_local',record)
    np.savez('runs/'+key+'_local.npz',hessians=np.stack(Hs),combined=H,
             tangent=U,restricted=R,grad=g,J=A,shifts=np.stack(dz),relaxed=y,relaxed_lam=l)
    print('asymptotic',dF,'remaining',(obj-vr)/625,'local',export,flush=True)
if __name__=='__main__':main(*sys.argv[1:])
