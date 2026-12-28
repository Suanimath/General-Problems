"""Follow the regular KKT path over independently prescribed mechanical clearances.

Both center and edge inequalities remain in the pool when one turns active.
At zero derivative margins the next trial proposes an active-set change, and
the optical KKT system is then re-solved before any score is recorded.
"""
from f4_kkt import *

def walk(cfg,x,ac,lam,H,warm=True):
    ac=np.array(ac,dtype=int)
    dest=Local(cfg,range(27)).target()
    seen=set()
    changes=[];history=[];nref=0
    for outer in range(10):
        if tuple(ac) in seen:raise ValueError('degenerate contact set')
        seen.add(tuple(ac))
        job=Local(cfg,ac)
        for it in range(20):
            z=job.eval(x,(8,22),True)
            a=z[ac+1,1:];v=z[ac+1,0]-dest[ac]
            if it==0 and (outer or not warm):
                lam=multipliers(z[0,1:],a)
            if (it==0 and (outer or not warm)) or it in (5,10,15):
                H=hessian(job,x,lam,2.e-5,(8,22))
                nref+=1
            d=linearized(H,a,z[0,1:],lam,v)
            norm=float(vmax(d[:N]));err=float(vmax(v))
            station=float(vmax(z[0,1:]-lam@a))
            history.append([outer,it,float(z[0,0]/625.),norm,err,station])
            if norm>1.8:raise ValueError('branch jump')
            if norm<3.e-8 and err<1.e-10 and station<2.e-6:break
            frac=min(1.,.08/max(norm,1.e-12))
            x=offset(x,frac*d[:N]);lam=lam+frac*d[N:]
        else:raise ValueError('no convergence')
        s=z[1:28,0]-dest
        if min(lam)<-1.e-9:
            j=int(lam.argmin());changes.append(['release',ALL[ac[j]]])
            ac=np.delete(ac,j)
        elif min(s)<-3.e-10 and int(s.argmin()) not in ac:
            j=int(s.argmin());changes.append(['impose',ALL[j]])
            ac=np.sort(np.r_[ac,j])
        else:
            assert min(s)>-4.e-9
            break
    else:raise ValueError('active set did not stabilize')
    return x,ac,lam,H,dict(changes=changes,total_steps=len(history),update_H=nref,trace=history,score=history[-1][2],
           active=ac.tolist(),multipliers=plain(lam),min_slack=float(min(s)),active_names=job.names)


def follow(src='f4n1',dst='f4path20',gap='.02',reserve='.001',rim='.001'):
    tic=time.monotonic();pathlog=[]
    assert dst.startswith('f4') and not path(dst).exists()
    conf=read(src);d=np.load('runs/'+src+'_kkt.npz')
    x=d['x'];H=d['H'];ac=d['active'];lam=d['lambda_final']
    first=np.array([conf['gap'],conf['reserve'],conf['rim_extra']])
    last=np.array(list(map(float,(gap,reserve,rim))))
    t=0.;inc=min(1.,.0015/max(1.e-6,last[0]-first[0]))
    n=0
    while t<1.:
        target=min(1.,t+inc)
        a,b,c=first+(last-first)*target
        cfg=setup(src,b,a,c)
        try:
            u,k,p,h,r=walk(cfg,x.copy(),ac.copy(),lam.copy(),H,n%7!=5)
        except (ArithmeticError,AssertionError,ValueError,np.linalg.LinAlgError) as fail:
            print('step rejected',target,a,inc,str(fail),flush=True)
            inc*=.4
            if inc<1.e-6:raise
            continue
        n+=1
        x,ac,lam,H=u,k,p,h;t=target
        r.update(fraction=t,gap=a,reserve=b,rim=c,elapsed=time.monotonic()-tic,x=plain(x))
        print('path',n,round(t,7),a,r['score'],r['total_steps'],r['changes'],flush=True)
        pathlog.append(r)
        write(dst+'_follow',dict(src=src,steps=pathlog))
        inc*=.77 if r['total_steps']>9 else 1.39
    M=Local(cfg,ac);H1=hessian(M,x,lam,4.e-5);H2=hessian(M,x,lam,2.e-5)
    H=(4*H2-H1)/3
    x,l,rows=primaldual(M,x,lam,H,9)
    v=M.eval(x);v2=M.eval(x,(32,128))
    limits=Local(cfg,range(27)).target()
    eig=eiginfo(H,v[ac+1,1:])[0]
    assert np.min(v[1:28,0]-limits)>-1.e-10 and l.min()>0 and eig.min()>0.

    out=update(cfg,x,M)
    path(dst).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    rec=dict(key=dst,source=src,active=ac.tolist(),contact_names=M.names,
        final=[str(t)for t in x],multipliers=dict(zip(M.names,plain(l))),target=plain(M.target()),slack_values=plain(v[1:28,0]),
        iterations=rows,score=float(v[0,0]/625),dense=float(v2[0,0]/625),elapsed=time.monotonic()-tic,
        eigenvalues_at_initial=plain(eig),primal_min=float(min(v[1:28,0])),final_hash=digest(path(dst)))
    write(dst+'_kkt',rec)
    np.savez('runs/'+dst+'_kkt.npz',x=x,lambda_final=l,H=H,H1=H1,H2=H2,values=v,active=ac)
    print('candidate',dst,rec['score'],rec['dense'],M.names,flush=True)
if __name__=='__main__':follow(*sys.argv[1:])

