"""LD01q. Test the asymptotic difference order and minimal real stencils.
No lens optimization. The glass perturbations are exactly those in LD01d.
"""
from check_half import *
import stencil as st
import section_fit as sf
import split_rays as sr
def intercept(z,X,line):
    return sr.right(z,X,line)[0][:,:2]
def chief(x):
    r=x.reshape(3,-1,2)
    return r[:,1:]-r[:,:1]
def rms(x):return np.sqrt(np.mean(np.sum(x*x,axis=-1)))
def case(name,lens,guard):
    z,_=point(lens)
    q=read(DATA/'LD01d'/f'{name}.json')
    a,b=half(z),half(z,True)
    x=refit(a,.65*a[9:]+.35*np.array(q['n1']))
    y=refit(b,.65*b[9:]+.35*np.array(q['n2']))
    l=join(x,b,z[18]);r=join(a,y,z[18])
    grid=.7*np.power(.8,np.arange(8))
    deltas=[];conditions=[]
    for k in range(3):
        M=sf.pupil_map(z,k)
        line=[];cond=[]
        for eps in grid:
            main=family(eps)
            s0=sr.left(z,main,k,EPD*eps);s1=sr.left(l,main,k,EPD*eps)
            base=intercept(r,s0,k)-intercept(z,s0,k)
            truth=intercept(r,s1,k)-intercept(z,s1,k)-base
            row=[];qs=[]
            for j in range(4):
                U,D=sf.changes(z,[r],k,sf.design(st.nodes(j,False),eps),eps)
                W,info=sf.fit(U,D,j)
                require(info['rank']==info['columns'],'rank loss')
                add=sf.predict(s1@M.T/eps,s0@M.T/eps,W,j)[:,:,0]
                row.append(rms(chief(truth-add)))
                qs.append(info['condition'])
            line.append(row);cond.append(qs)
            guard.tick(0,1)
        deltas.append(line);conditions.append(cond)
    dy=np.array(deltas)
    slope=np.log(dy[:,:-1]/dy[:,1:])/np.log(grid[:-1]/grid[1:])[None,:,None]
    return dict(grid=grid,orders=[1,3,5,7],error=dy,slope=slope,condition=conditions)
def main():
    root=DATA/'LD01q';guard=Guard(root)
    tab=[]
    for i,(key,v)in enumerate(read(DATA/'DG32/subset.json').items()):
        p=root/(key+'.json')
        if not p.exists():
            u=process_time();t=perf_counter()
            row=case(key,v,guard)
            save(p,dict(**row,cpu=process_time()-u,wall=perf_counter()-t))
        tab.append(read(p))
        guard.tick(i+1,16)
    s=np.median([v['slope']for v in tab],axis=0)
    a=np.median([v['error']for v in tab],axis=0)
    detail=dict(n=len(tab),grid=tab[0]['grid'],orders=tab[0]['orders'],median_slope=s,
          median_error=a,condition_max=np.max([v['condition']for v in tab],axis=(0,1,2)))
    save(root/'summary.json',detail)
    print(s)
    print(a[:,-1])
if __name__=='__main__':main()

