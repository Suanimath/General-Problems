"""Full constrained-Hessian check of the two new normal directions (power,
thickness) and the two zero-curvature coordinates (bend, axial location).
The old lens minimum lies on a smooth, strictly complementary contact stratum.
No relaxed 7th lens or zero thickness is a competition result.
"""
import sys
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import root
from r5ast_spc5 import Five, insert, Clock, read, write
from r5ast_spc_pressure import vectors, direct
from r5ast_spc_kkt import Hmatrix, maxabs, Bad


def verify(a, C, b, scale, clock):
    z,t,n,m,width,unit=vectors(C,scale)
    x,M,f,g,s,A=direct(C,a,scale,b,clock,True)
    ac=np.asarray(a["ac"],int)
    mu=np.asarray(a["mu"],float)
    A=A[ac]
    old=A[:,:-4]
    assert np.linalg.matrix_rank(old)==len(mu)
    Z=null_space(old)
    W=-np.linalg.lstsq(old,A[:,-4:],rcond=None)[0]
    T=np.block([[Z,W],[np.zeros((4,Z.shape[1])),np.eye(4)]])
    H,anti=Hmatrix(x,M,C.slot,C.k,a["level"],clock,ac,mu,h=6.e-6,rich=True)
    h=T.T@H@T
    K=h[:-4,:-4]
    V=-np.linalg.solve(K,h[:-4,-4:])
    Q=h[-4:,-4:]+h[-4:,:-4]@V
    H0=np.block([[np.zeros((2,2)),Q[:2,2:]],[Q[2:,:2],Q[2:,2:]]])
    J=np.diag([1/unit,1.])@Q[2:,:2]@np.diag([1/unit,1.])
    block=Q[2:,:2]
    ev=np.linalg.eigvalsh(h)
    qev=np.linalg.eigvalsh(Q)
    previous=np.linalg.eigvalsh(K)
    basis=np.vstack([V,np.eye(4)])
    replay=basis.T@h@basis
    regressor=(T@basis).T@M
    drift=maxabs(Q-H0)
    diff=np.linalg.norm(Q-H0,2)
    minsv=np.linalg.svd(block,compute_uv=False)[-1]
    out=dict(k=C.k,where=C.where,b=b,rms_um=np.sqrt(2*f),grad=maxabs(g),slack=float(s.min()),
        contact=maxabs(s[ac]),dual=float(mu.min()),old_eig=previous,full_eig=ev,anti=anti,
        relanti=anti/maxabs(H),tangent_error=maxabs(A@T),upper_left_max=drift,
        error_norm=diff,zero_vs_negative_margin=diff/abs(qev[1]),schur=Q,schur_eig=qev,
        null_cross=maxabs(h[:-2,-4:-2]),apply_error=maxabs(Q-replay),regressor=regressor,
        Jphysical=J,detJ=np.linalg.det(J),minsv=minsv)
    out["index2"]=bool(
        a["strict"] and out["grad"]<3.e-6 and out["slack"]>-2.e-9
        and out["contact"]<2.e-9 and previous.min()>1.e-6 and out["tangent_error"]<1.e-8
        and ev[1]<-1.e-8 and ev[2]>1.e-8 and qev[1]<-1.e-8 and qev[2]>1.e-8
        and out["relanti"]<1.e-6 and minsv>1.e-6 and diff<0.05*abs(qev[1]))
    return out


def check(tag="r5ast_spcMI2"):
    a=read("r5ast_spc7A")["trials"][0]["anchor"]
    q=Five.load(a["q"])
    v8=read("r5ast_v8Pivot")
    clock=Clock(80)
    scale=v8["baseAudit"]["scale"]
    rows=[]
    for sample in v8["data"]:
        assert sample["converged"]
        k,m=sample["k"],sample["mat"]
        def evalpair(r):
            C=insert(q,k,r[1],m)
            return direct(C,a,scale,r[0],clock)
        u0=np.array([sample["c"],sample["where"]])
        def resid(u):
            return evalpair(u)*np.array([.01,1.])
        J0=[[sample["J"]["C"],sample["J"]["Z"]],[sample["J"]["TC"],sample["J"]["TZ"]]]
        row=dict(k=k,mat=m,u0=u0,v8_J=J0,old_resid=evalpair(u0))
        try:
            result=root(resid,u0,method="hybr",options=dict(xtol=1.e-10,eps=1.e-13,
                 diag=[100.,1.],maxfev=70))
            b,where=result.x
            C=insert(q,k,where,m)
            row.update(solution=result.x,success=result.success,solver=result.message,
                residual=evalpair(result.x),nfev=result.nfev)
            row["check"]=ev=verify(a,C,b,scale,clock)
            row["J_error"]=np.array(J0)-ev["Jphysical"]
            print(k,b,where,"index2",ev["index2"],"negative",ev["full_eig"][:3],
                "det",ev["detJ"],"grad",ev["grad"],"old",row["old_resid"],flush=True)
        except (Bad,AssertionError,np.linalg.LinAlgError) as e:
            row["failure"]=str(e)
            print("skipped",k,e,flush=True)
        rows.append(row)
        write(tag,dict(source="r5ast_v8Pivot",rows=rows,clock=clock.report()))


if __name__=="__main__":
    check(*sys.argv[1:])
