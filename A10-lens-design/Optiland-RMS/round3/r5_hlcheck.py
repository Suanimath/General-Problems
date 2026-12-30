"""Check the optical part of the adjoint after cancelling stiff spec penalties."""
from r5_hlens import *
from r5_hsearch import Trial
def validate():
    test()
    rng=np.random.default_rng(9411)
    rows=[]
    for form in [0,1,2]:
        for mode in [0,4]:
            f=Model(form,mode);g=Model(form,mode+1)
            x=rng.uniform(-.2,.2,37)
            if form:x[:12]*=.4
            y,u=f(x,True);z,v=g(x,True)
            assert y[0]<1.e7 and z[0]<1.e7 and y[16]==0
            # The weights (10,20), (5,10) cancel exactly for EFL and
            # invalidity. There are no air collisions in these probes.
            a=2*u[0]-v[0]
            h=rng.normal(size=(14,37));h/=np.linalg.norm(h,axis=1)[:,None]
            def derivative(e):
                y=f(x+h*e);z=f(x-h*e)
                assert np.max(y[:,16])==0. and np.max(z[:,16])==0.
                return (y[:,17]-z[:,17])/(2.*e)
            d=(4*derivative(1e-6)-derivative(2e-6))/3
            shift=np.linalg.norm(h@a-d)/np.linalg.norm(d)
            print('optical',form,mode,y[17],shift,flush=True)
            assert shift<1.e-5
            rows.append(dict(form=form,mode=mode,rms=float(y[17]),relative=float(shift)))
    save('runs/r5_hlOptic.json',rows)
if __name__=='__main__':
    validate()
    if len(sys.argv)>1:
        a=Trial(*sys.argv[1:]);a.search();a.refine()
