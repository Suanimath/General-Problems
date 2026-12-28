"""Matched three-colour optical updates and full autocorrelation validation."""
from sector import *
import screen
import csv
screen.absorb.update(power)

trial=[(3,4,14,.16),(4,5,18,1.),(5,7,12,4.)]
broad=[(3,4,26,.13),(4,5,24,1.),(5,7,15,4.)]
long=[(4,5,24,.5),(5,7,30,3.),(6,7,22,12.)]
settings=dict(smoke=trial,main=broad,dense=long)


def result(Z,I,pars,N=128):
    E,F=pars[4:6];o=[]
    for start in range(0,len(Z),max(2,157000//(N*N))):
        j=slice(start,start+max(2,157000//(N*N)))
        s,m=screen.measure(Z[j],I[j],stop_slot,E,F,N)
        o.extend(s.tolist())
    y,c,v=trace(cp.asarray(Z),I,pars,5,7)
    d=cp.max(c[:,0],axis=1).get()
    bound=cp.sum(y[:,0]**2,axis=1).get()/8
    good=v.get()&np.isfinite(o)
    depth=np.array([alpha[i,0]@physical(z,i,stop_slot,E,F)[16:32:2]for z,i in zip(Z,I)])
    return np.array(o),d,bound,depth,good


def record(tag,Z,I,pars,rows,quality='main',N=128):
    print('geometry candidates',tag,len(I),'settings',quality,'GPU',cp.cuda.runtime.getDeviceProperties(0)['name'],'FP64',flush=True)
    now=time.monotonic()
    parts=[];cap=88
    for j in range(0,len(I),cap):
        parts.append(refine(Z[j:j+cap],I[j:j+cap],pars,settings[quality],verbose=(j+cap>=len(I))))
        print('progress',tag,j,len(parts[-1]),'wall',round(time.monotonic()-now,1),flush=True)
    zz=np.vstack(parts)
    o,d,b,depth,good=result(zz,I,pars,N)
    allowed=good&(d<.004)
    order=np.flatnonzero(allowed)
    order=order[np.argsort(o[order])]
    print('finite, accepted by proxy',good.sum(),len(order),'control',o[-1],d[-1],flush=True)
    np.savez('models/'+tag+'.npz',z=zz,I=I,spec=pars,score=o,violation=d,surrogate=b,depth=depth,
             good=good,rows=rows,order=order,N=N,slot=stop_slot,efl=pars[4],fno=pars[5],stages=settings[quality])
    with open('runs/'+tag+'_summary.csv','w',newline='')as h:
        w=csv.writer(h)
        w.writerow(['index','source_row','N','prediction','autocorrelation','proxy_violation','blue_axial_depth','finite','considered','materials'])
        for j,i in enumerate(I):
            w.writerow([j,rows[j],N,b[j],o[j],d[j],depth[j],int(good[j]),int(allowed[j]),' + '.join(names[k] for k in i)])
    for u in (0.,.88,.92):
        idx=order[np.exp(-depth[order])>u]
        print('shortlist',tag,u,[(int(rows[k]),round(float(o[k]),10),round(float(d[k]),7))for k in idx[:5]],flush=True)


def run(src,tag,preset,quality):
    data=np.load('models/abs_'+src+'_screen.npz')
    rows=np.arange(len(data['I']))
    if quality=='smoke':
        rows=np.unique(np.r_[data['order'][:9],99,100,102,204,rows[-1]])
    record(tag,data['z'][rows],data['I'][rows],spec(preset),rows,quality)


if __name__=='__main__':
    run(*sys.argv[1:])
