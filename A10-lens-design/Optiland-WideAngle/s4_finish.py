"""Reoptimize only the geometry of a catalogue design and verify the export."""
from s4_real import *
from s4_price import prices
import distortion

def polishcase(seed,tag,guard='1',preset='full'):
    assert tag.startswith('s4')
    f=Path('runs/'+seed+'.json')
    p=json.loads(f.read_bytes()) if f.exists() else json.loads(Path('models/'+seed+'.json').read_bytes())
    I=np.asarray([names.index(k) for k in p['ids']])
    fac=float(guard)
    E,F=23.52+.00001*fac,3.8+.000002*fac
    job,x=setup_real(p.get('source',seed),np.array(p['z']),I,step=.125,guard=fac,limits=(E,F))
    assert job.slot==p['slot']
    job.dlimit=.019998
    if fac<.85:job.stop_clearance=.00051
    phases=[(6,7,29,0),(7,8,20,256),(9,11,21,256)]
    if preset=='short':phases=[(6,7,18,0),(6,8,14,256)]
    if preset=='high':phases=[(8,10,30,256),(10,12,20,256),(12,14,16,256)]
    if preset=='raw':phases=[]
    stages=[]
    for n,m,it,k in phases:
        x=solve(job,x,n,m,it,k,lm=1.e-6,marker=stages)
    diag=prices(job,x,9,11)
    radii,q,check=assign(job,x)
    args=prescription(x[:33],I,job.slot,E,F)
    d=mtf(args,256)
    print(tag,'independent',d['score'][0],'grid',q,'transmission',np.min(d['absorption_only_transmission']),flush=True)
    assert q['edge']>1 and q['center']>2 and q['air']>0 and q['max_d']<.02 and q['ttl']<80 and q['bfd']>12. and q['minL']>0 and check['max_cap']<1.
    save(tag,x[:33],I,job.slot,E,F,predicted=diag['estimate'],gap=job.gap,margin=diag['min_slack'],fixed_face_radii_mm=radii.tolist())
    dist=distortion.check(tag)
    assert dist['max_absolute_distortion_pct']<2.
    results=dict(seed=seed,guard=fac,preset=preset,slot=job.slot,kkt=diag,trace=d,checks=q,illumination=check,stages=stages,distortion=dist,
          reserve=[job.gap,job.margin,job.stop_clearance,job.dlimit,E,F],cap_limit=job.cap_limit,blank_buffer=job.blank_buffer,flat_support=False)
    Path('runs/'+tag+'_envelope.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    from verify import build
    build(tag)
    print('exported',tag,d['score'][0],flush=True)
if __name__=='__main__':polishcase(*sys.argv[1:])

