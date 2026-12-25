"""DG04. First-surface elimination, equal-radius ablation and derivative checks."""
from media import *
from quality_dg import dense,point,export

def allowed(v,cylinder=False,eps=.255):
    if not legal(v):return False
    if cylinder:
        z=np.asarray(v['z'])
        clear=np.array(v['heights'])[:,None]
        try:g,_,_=common_clearance(z,clear,False,0.)
        except ArithmeticError:return False
        if min(g)<eps:return False
    return True

def check(root,guard):
    results=[]
    for j,name in enumerate(['case_2_abbe','case_1_abbe','case_12_mahal']):
        a=read(DATA/'DG03/candidates.json')[name]
        z,g=point(a)
        piv=[0,9,4][j]
        p=Parameterization(z,a['f'],a['free'],pivot=piv)
        e=rule(k=4)
        offset=z[18]-parax(z)[1]
        z[18]=offset
        def r(x,grad=False):
            t,M=focus(x,a['f'],x[18] if a['free'] else 0.,grad,piv)
            y,J,_=metric(t,e,grad,margin=.65,buff=.006,beta=.15,pivot_sign=p.sign[piv],pivot=piv,cylinder=True)
            if not grad:return np.r_[t,y]
            if not a['free']:M[:,18]=0.
            return np.r_[t,y],np.vstack((M,J@M))
        y,J=r(z,True)
        errors=[]
        for i in range(len(z)):
            d=1.e-5 if i<10 else 5.e-5 if i<19 else 1.e-6
            u=EYE[i]*d
            D=(r(z-2*u)-8*r(z-u)+8*r(z+u)-r(z+2*u))/(12*d)
            errors.append([np.linalg.norm(D-J[:,i])/max(1.,np.linalg.norm(J[:,i])),
                 np.linalg.norm(D[37:]-J[37:,i])/max(.01,np.linalg.norm(J[37:,i]))])
            if i%5==0:guard.tick(j,4)
        results.append(dict(i=j,name=name,pivot=piv,errors=errors,maximum=np.max(errors)))
        print(j,np.max(errors,axis=0),flush=True)
        save(root/'derivatives.json',results)
        require(np.max(errors)<3.e-6,'derivative discrepancy')
def study():
    root=DATA/'DG04';guard=Guard(root)
    if not (root/'derivatives.json').exists() or len(read(root/'derivatives.json'))<3:check(root,guard)
    cases=[(c,i,relax) for c in [True,False] for i in (4,5,7,6,1,0,3,2) for relax in [True,False]]
    for j,(c,i,relax) in enumerate(cases):
        p=root/f'trial_{j}.json'
        if p.exists():continue
        a=read(DATA/f'DG02/trial_{i}.json')
        x=np.array(a['start']);g=a['ids']
        free=a['free'];model=glass() if relax else None
        params=dict(free=free,k=5,beta=.15,guard=guard,pivot=0,cylinder=c)
        t=solve(x,model=model,maxcall=105,**params)
        y=dict(source=i,cylinder=c,free=free,relax=relax)
        if relax and 'z' in t:
            y['relaxed']=t
            g=glass().nearest(t['z'],'abbe')
            z=apply_material(t['z'],g)
            y['start']=z
            t=solve(z,maxcall=82,**params)
        y.update(ids=g,fit=t)
        brief(j,t)
        if allowed(t,c):
            d=straight(t['z'],g,free=free)
            y['full_grid']=d
            print(' eligible',round(1.e6*d['F'],4),flush=True)
        save(p,y)
        guard.tick(j+1,len(cases))
    export(root)
if __name__=='__main__':study()
