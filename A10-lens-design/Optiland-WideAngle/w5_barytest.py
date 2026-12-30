"""Check the optical moment representation in the search chart."""
from w5_cont import *
import w5_bary as interp
from w5_replay import real
def audit(tag="w5barCheck",anchors="w5arc2,w5ac0,w5arc6"):
    ticks=time.monotonic();cpu=time.process_time()
    print(w5_stats.install(),flush=True)
    doc=[];gpu=os.getenv('DEVICE_RMS')=='gpu'
    for key in anchors.split(','):
        ref,y,I,free=load_branch(key)
        X=decode(y)[0]
        cases=[X] if free else [X,export(y,I)]
        for x in cases:
            job=Model(ref,(),(),100,ds=.5).job
            if len(x)==35:
                job,tmp=real(ref,X,I,guard=1.,floor=.05,cap=.999954)
                job.__class__=SharedRows;job.split_cap=True
            n,m,disk=6,8,256
            t=time.process_time()
            a,b,c=state(job,x,n,m,disk)
            d0=time.process_time()-t;grad0=a.v@a.j*.25
            cols=np.setdiff1d(np.arange(len(x)),[6,21,31,41,42,43,65,66,67])
            chamber={}
            configs=[(5,7,.76),(7,9,.8),(9,11,.8)]
            for it,(r,s,beta) in enumerate(configs):
                for eng in (['legacy','cpu','gpu']if gpu else ['legacy','cpu']):
                    if eng!='legacy' and it!=1:continue
                    for damp in [False,True] if it==1 else [False]:
                        with interp.sweep(r,s,beta,eng,damp)as q:
                            for rep in range(2):
                                t=time.process_time();w=time.monotonic()
                                u,g,h=state(job,x,n,m,disk)
                                dt=time.process_time()-t;wall=time.monotonic()-w
                            d=u.v@u.j*.25
                            if eng=='legacy' and not damp:chamber[(r,s)]=d
                            dm=max(abs(d[cols]-chamber[(r,s)][cols]))
                            if dm>2.e-8:raise ArithmeticError(('gradient',dm,it,eng))
                            df=abs(val(u)-val(a));ctr=max(abs(g.v-b.v))
                            assert df<5.e-5 and ctr<1.e-8
                            grad=float(max(abs(grad0[cols]-d[cols])))


                            check=None
                            if it==1:
                                v=np.zeros_like(x);v[cols]=np.random.default_rng(7852).normal(size=len(cols))
                                v/=np.linalg.norm(v)
                                e=3.e-7
                                f1=val(state(job,x+e*v,n,m,disk)[0])
                                f0=val(state(job,x-e*v,n,m,disk)[0])
                                check=abs((f1-f0)/(2*e)-v@d)
                                assert check<5.e-6,(key,check)
                            row=dict(model=key,size=len(x),basis=(r,s,beta),engine=eng,
                              damping=damp,t0=d0,search_s=dt,wall=wall,nominal=val(a),interpolated=val(u),
                              value_error=df,constraints=ctr,grad_error=grad,identity=dm,fd=check,
                              OTF_pupils=[q.pupil,q.baseline])
                            doc.append(row)
                            print(key,len(x),r,s,eng,damp,df,grad,dm,check,dt,flush=True)
    note=dict(results=doc,wall=time.monotonic()-ticks,cpu=time.process_time()-cpu,legacy=w5_stats.read(),
        cpu_reverse=interp.reverse.counts().tolist(),gpu=interp.reverse.GPU_CALLS)
    Path('runs/'+tag+'.json').write_text(json.dumps(note,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':audit(*sys.argv[1:])
