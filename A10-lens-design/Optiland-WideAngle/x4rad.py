"""Probe the one radiation-resistant glass with sizable blue absorption.

The counterfactual is purely an index-held sensitivity test. The separate
move function writes only a catalogue menu. x4bridge must realize the
full dispersion and absorption of that glass before it can be considered.
"""
from x4focal import *
from x4glue import actual,using_actual
from optical import wl,beam
import x4map
from model import excluded
rad=names.index('SCHOTT:SF6G05')
assert names[rad]not in excluded and rad in known

def map_power(src,dst,N='96'):
    assert dst.startswith('x4')
    N=int(N);tim=time.monotonic()
    s,j,r=actual(src)
    a,stamp=using_actual(x4map.stamp,src,N)
    base,grad=x4map.evaluate(stamp,a,True)
    real=mtf((s,j,r),N)
    assert abs(real['score'][0]-base)<1.e-11
    rows=[]
    for k in range(8):
        if k==2:continue
        b=a.copy();b[k]=alpha[rad]
        score=x4map.evaluate(stamp,b)
        transmission=np.array([[np.mean(np.exp(-L@b[:,w])) for w,(L,_) in enumerate(line)]for line in stamp])
        rows.append(dict(position=k+1,score=score,delta=score-base,derivative=float(grad[k]@(b[k]-a[k])),
            by_colour=transmission.min(0).tolist(),T_min=float(transmission.min())))
    probes=np.array([[0,0],[0,1],[0,-1],[1,0],[-1,0]],float)
    shifts=[]
    for field in (0,10,20,30):
        for w in range(3):
            y=beam(s,j,r,field,w,probes)
            for tag,z in zip('TS',[y[1,3]-y[2,3],y[3,2]-y[4,2]]):
                for size in (256,512):
                    lag=(size-1)*20.*wl[w]/abs(z)
                    shifts.append(dict(field=field,wave=w,axis=tag,N=size,lag=lag,distance=abs(round(lag)-lag)))
    shifts.sort(key=lambda r:r['distance'])
    info=dict(src=src,actual=False,glass=names[rad],held_refractive_index=True,N=N,baseline=base,
        probe=rows,baseline_lags=shifts,seconds=time.monotonic()-tim)
    Path('runs/'+dst+'_rad.json').write_text(json.dumps(info,indent=1)+'\n')
    print('sensitivity',src,[(r['position'],round(r['delta']*1.e6,2),round(r['T_min'],4))for r in rows],shifts[0],flush=True)

def menu(src,dst,positions='512678'):
    assert dst.startswith('x4')and not Path('models/'+dst+'.npz').exists()
    job,x=chart(src,.5)
    I=[]
    for k in positions:
        j=int(k)-1
        assert j!=2
        ii=job.I.copy();ii[j]=rad;I.append(ii)
    np.savez('models/'+dst+'.npz',base=x,ref=src,slot=13,axis='corner',I=np.stack(I),positions=positions)
    print('radiation-resistant',src,dst,names[rad],positions,flush=True)

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
