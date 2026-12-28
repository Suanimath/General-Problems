"""Full independent polychromatic OTF after paired geometry disturbances.

Compare frozen prescriptions on the same preregistered eight mirrored pairs.
Include worst RMS examples from each design separately. Report all failures,
rather than deleting impaired rays. No re-optimization, best focus or field
weight changes are performed. This is not an official contest re-grade.
"""
from x4sensitivity import *

def panel(dst,*keys):
    assert dst.startswith('x4')and len(keys)>=2
    target=Path('runs/'+dst+'_fieldstress.json')
    assert not target.exists()
    K=8
    power=10;seed=73531
    v=qmc.Sobol(d=31,scramble=True,seed=seed).random_base2(power)
    delta=np.vstack([2*v-1.,1.-2*v])
    pairs=list(range(K))+list(range(len(v),len(v)+K))
    stress={}
    for key in keys:
        assert key.startswith('x4')
        box=json.load(open('runs/'+key+'_replicate.json'))
        assert box['seed']==seed and box['number']==len(delta)
        with open('runs/'+key+'_replicate.csv')as file:
            rows=list(csv.DictReader(file))
        assert len(rows)==len(delta)
        i=max(range(len(rows)),key=lambda j:float(rows[j]['max_RMS_um']))
        stress[key]=i
    tests=[-1]+pairs+sorted(set(stress.values())-set(pairs))
    P,W=pupil()
    freq=(20.,40.,80.,100.)
    data=dict(N=256,freq=freq,seed=seed,power=power,pairs=pairs,selected_adverse_RMS=stress,
        conditions='Uncompensated geometry errors. Full linear pupil autocorrelation at fixed fields. No manufacturing distribution assumed.',
        records=[])
    for key in keys:
        report=json.load(open('models/'+key+'.report.json'))
        assert report['eligible']and report['official']
        s,j,R=fixed(report)
        assert j==5 and len(s)==15
        radii=np.array([q['clear_radius_mm']for q in report['prescription']['surfaces']])
        digest=hashlib.sha256(Path('models/'+key+'.optiland.json').read_bytes()).hexdigest()
        assert digest==json.load(open('runs/'+key+'_audit.json'))['sha256']
        paths=[];tick=time.monotonic()
        for i in tests:
            u=delta[i] if i>=0 else np.zeros(31)
            a=s.copy();r=radii.copy()
            a[:,0]*=(1.+1.e-4*u[:15]);a[:,1]+=.002*u[15:30];r[j]=R+.0005*u[30]
            probe=sample(a,j,r[j],r,P,W)
            w=mtf((a,j,r[j]),256,freq=freq)
            clear=float(np.min(np.delete(r-np.array(w['radii']),j)))
            valid=bool(probe['passes']and clear>0. and w['min_travel']>0. and w['max_aim']<1.e-8)
            if i<0:assert valid and abs(w['score'][0]-report['score'])<1.e-10
            paths.append(dict(index=i,passes=valid,geometry=probe,full_grid_clearance_um=clear*1.e3,
                deficit=w['score'],minimum_mtf=np.min(w['mtf'],axis=(0,1)).tolist(),
                MTF=w['mtf'],transmission=w['absorption_only_transmission']))
        paired=np.array([r['deficit']for r in paths if r['index']in pairs])
        valid=sum(r['passes']for r in paths if r['index']in pairs)
        summary=dict(key=key,digest=digest,seconds=time.monotonic()-tick,pair_passes=valid,
           pair_count=len(pairs),pair_mean_deficit=paired.mean(0).tolist() if valid==len(pairs)else None,
           pair_max_deficit=paired.max(0).tolist() if valid==len(pairs)else None,tests=paths)
        data['records'].append(summary)
        target.write_text(json.dumps(data,indent=1)+'\n')
        print(key,valid,summary['pair_mean_deficit'],summary['pair_max_deficit'],summary['seconds'],flush=True)
if __name__=='__main__':panel(*sys.argv[1:])

