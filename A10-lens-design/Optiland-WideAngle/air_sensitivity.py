"""Same physical perturbations of all seven air gaps with a fixed, real stop.

The gap containing the stop is varied downstream, keeping the stop fixed
relative to the preceding element.  All following elements and the detector
move together. This is a diagnostic of sensitivity, not a yield prediction.
"""
from screen import *
import optical
import csv
absorb.update(json.loads(Path('runs/bulk_power.json').read_text())['known'])
optical.absorption=lambda name:np.asarray(absorb[name])


def packed(s,slot,R):
    stop=2*slot
    assert len(s)==17 and np.all(s[stop,2:5]==1.) and s[stop,0]==0.
    t=np.delete(s,stop,axis=0);t[stop-1,1]+=s[stop,1]
    A=1.;B=C=0.;D=h=1.
    for j in range(stop):
        v=s[j,3];p=(v-h)*s[j,0]
        C-=A*p;D-=B*p
        A+=s[j,1]*C/v;B+=s[j,1]*D/v
        h=v
    E,e,X=optical.para(s,stop)
    assert abs(A-e)<1.e-10
    return np.r_[t[:,0],t[:,1],t[::2,2:5].ravel(),R,s[stop-1,1]/t[stop-1,1],1.,A,B],X,t[::2,5:8]


def test(key,N=256,h=.2):
    lens=json.loads(Path('models/'+key+'.json').read_bytes())
    official=json.loads(Path('models/'+key+'.report.json').read_bytes())
    assert official['eligible'] and official['official']
    p=official['prescription'];slot=lens['slot'];stop=slot*2
    s0,b,R=optical.get(key)
    assert b==p['stop_surface']==stop
    face=np.array([r['clear_radius_mm']for r in p['surfaces']])
    phi=np.arange(180)*np.pi/90.
    pupil=np.vstack([[[0.,0.]],np.stack((np.sin(phi),np.cos(phi)),1)])
    # Nominal, then positive and negative displacement of each actual air interval.
    trials=[(0,0.)]+[(j,t*h)for j in range(1,8)for t in (-1,1)]
    frames=[];rows=[]
    for j,delta in trials:
        s=s0.copy()
        after=2*j-1+int(j>=slot)
        if j:
            assert s[after,3]==1. and s[after+1,3]>1.
            s[after,1]+=delta*.001
            assert s[after,1]>0.
        frames.append(packed(s,slot,R))
        rim=np.zeros(len(s));travel=np.inf
        for theta in range(31):
            for k in range(3):
                q=optical.beam(s,stop,R,theta,k,pupil,rim)
                travel=min(travel,float(q[:,6].min()))
        clearance=float(min(np.delete(face-np.sqrt(rim),stop)))
        rows.append(dict(gap_after=j,shift_um=delta,surface=after if j else -1,
             min_sample_radial_um=clearance*1e3,min_travel_um=travel*1e3))
    outputs=[]
    for j in range(0,len(frames),2):
        S,X,T=[cp.asarray(np.ascontiguousarray(a))for a in map(np.stack,zip(*frames[j:j+2]))]
        val,_=measure_prepared(S,X,T,slot,N)
        outputs.extend(map(float,val))
    ref=outputs[0]
    assert abs(ref-official['score'])<1.e-10 and np.isfinite(outputs).all()
    for r,v in zip(rows,outputs):
        r.update(unclipped_loss=v,relative_pct=100*(v/ref-1))
    j=int(np.argmax(outputs))
    out=dict(key=key,N=N,shift_um=h,base=ref,peak_increase_pct=rows[j]['relative_pct'],
       worst_interval=rows[j]['gap_after'],minimum_sample_radial_um=min(r['min_sample_radial_um']for r in rows),
       minimum_travel_um=min(r['min_travel_um']for r in rows),
       sum_symmetric_penalties_pct=sum(r['relative_pct']for r in rows[1:])*.5,
       warning='Fixed normalized pupil. If the sampled radial margin is negative, the diagnostic ignores resulting clipping. No eligibility, tolerancing or production-yield claim.',rows=rows)
    # Off-nominal comparison on the most affected interval using scalar ray tracing.
    j0=rows[j]
    s=s0.copy();s[j0['surface'],1]+=j0['shift_um']*.001
    v=optical.mtf((s,stop,R),N)['score'][0]
    assert abs(v-outputs[j])<1.e-10
    out.update(peak_cpu_loss=v,max_case_crosscheck=abs(v-outputs[j]))
    Path('runs/'+key+'_air_sensitivity.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('stability',key,out['peak_increase_pct'],out['worst_interval'],out['minimum_sample_radial_um'],out['sum_symmetric_penalties_pct'],flush=True)


if __name__=='__main__':
    for key in sys.argv[1:]:test(key)
