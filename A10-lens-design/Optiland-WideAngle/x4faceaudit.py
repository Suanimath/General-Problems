"""Full-aperture checks for a circular stop located on the third rear face."""
from x4face import *
from x4check import wrapped
from optical import get
from audit import fixed
import beam_audit,hashlib

def reverse(s,j,R,f,w,P):
    r=beam(s,j,R,f,w,P)
    Q=np.column_stack((r[:,:2],np.zeros(len(P))))
    V=np.column_stack((r[:,2:4],np.sqrt(1.-np.sum(r[:,2:4]**2,axis=1))))
    forward=[];back=[];margin=[];witness=[]
    for i in range(len(s)-1,-1,-1):
        c=s[i,0];Q[:,2]+=s[i,1]
        a=Q[:,2]-.5*c*np.sum(Q**2,axis=1)
        b=V[:,2]-c*np.sum(V*Q,axis=1)
        disc=b*b+2.*c*a
        assert disc.min()>0.
        ct=np.sqrt(disc)
        dist=2.*a/(b+ct)
        assert dist.min()>0.
        Q-=V*dist[:,None]
        stop_error=None
        if i==j:
            stop_error=float(np.max(abs(Q[:,:2]-R*P)));assert stop_error<2.e-8
        N=-c*Q;N[:,2]+=1.
        eta=s[i,2+w]/(1. if i==0 else s[i-1,2+w])
        delta=1.-eta*eta*(1.-disc)
        assert min(delta)>0.
        ci=np.sqrt(delta)
        V=eta*V+(ci-eta*ct)[:,None]*N
        back.append(float(ci.min()));forward.append(float(ct.min()))
        margin.append(float(dist.min()))
        witness.append(P[ct.argmin()].tolist())
    ref=np.array([0.,np.sin(np.deg2rad(f)),np.cos(np.deg2rad(f))])
    err=float(abs(V-ref).max());assert err<2.e-8
    return dict(field=float(f),wave=w,cos_incident=back[::-1],cos_transmitted=forward[::-1],
                min_segment=margin[::-1],worst_pupil=witness[::-1],reverse_error=err)

def check(key,full=True):
    assert key.startswith(('x4','s4'))
    data=json.load(open('models/'+key+'.report.json'))
    assert data['eligible'] and data['official']
    spec=json.load(open('models/'+key+'.json'))
    args=fixed(data);s,j,R=args
    if spec.get('joint'):
        from x4glue import actual,analyze as analyze_joint
        expected=actual(key)
        assert len(s)==(14 if spec.get('contacts')==[3,7] else 15) and j==5
    else:
        expected=get(key)
        assert len(s)==16 and j in (5,6)
    assert j==expected[1] and abs(R-expected[2])<1.e-10 and abs(s-expected[0]).max()<1.e-10
    radii=np.array([x['clear_radius_mm']for x in data['prescription']['surfaces']])
    assert abs(radii-np.array(spec['interface_clear_radii_mm'])).max()<1.e-10
    assert abs(radii[j]-R)<1.e-10
    d=wrapped(key,256,args=args);hd=wrapped(key,512,args=args)
    ref=np.array([data['mtf'][t]for t in ('tangential','sagittal')]).T
    dref=np.array([data['mtf_convergence'][t]for t in ('dense_tangential','dense_sagittal')]).T
    delta=float(abs(np.array(d['mtf'])[:,:,0]-ref).max())
    delta2=float(abs(np.array(hd['mtf'])[:,:,0]-dref).max())
    assert max(delta,delta2)<1.e-8 and abs(d['score'][0]-data['score'])<1.e-10
    print('matched',key,d['score'],delta,delta2,flush=True)
    diag=wrapped(key,96,fields=tuple(range(31)),freq=(10.,20.,40.,80.,100.),args=args)
    beam_audit.run(key)
    ray=json.load(open('runs/'+key+'_ray_audit.json'))
    assert ray['min_nonstop_clearance_mm']>0.
    h,scan=rimcheck(s,j,R,481,1440,True)
    net=np.delete(radii-h,j)
    assert net.min()>0.
    mech=analyze_joint(s,j,R,radii) if spec.get('joint')else analyze(s,j,R,radii)
    assert mech['edge']>1. and mech['min_separation']>0. and mech['center']>2.
    digest=hashlib.sha256(Path('models/'+key+'.optiland.json').read_bytes()).hexdigest()
    scan.update(nonstop_clearance_mm=net.tolist(),min_clearance_mm=net.min(),submission_sha256=digest)
    Path('runs/'+key+'_fixed_rim.json').write_text(json.dumps(scan,indent=2)+'\n')
    print('rim',key,scan['rays'],net.min(),flush=True)
    if full:
        t=np.arange(360)*2*np.pi/360.
        radial=np.r_[np.arange(0.,1.,.05),np.linspace(.95,1.,25)]
        P=np.column_stack((np.outer(radial,np.sin(t)).ravel(),np.outer(radial,np.cos(t)).ravel()))
        samples=[reverse(s,j,R,f,w,P)for f in np.arange(0.,30.01,2.5)for w in range(3)]
        ct=np.array([smp['cos_transmitted']for smp in samples]);ci=np.array([smp['cos_incident']for smp in samples])
        k,m=np.unravel_index(np.argmin(ct),ct.shape)
        summary=dict(min_cos_transmitted=float(ct.min()),min_cos_incident=float(ci.min()),field=samples[k]['field'],
                     wave=samples[k]['wave'],surface_index=int(m),pupil=samples[k]['worst_pupil'][m],
                     max_reverse_direction_error=max(row['reverse_error']for row in samples),count=len(P)*len(samples))
        Path('runs/'+key+'_reverse.json').write_text(json.dumps(dict(summary=summary,samples=samples),indent=1)+'\n')
        print('reverse',key,summary,flush=True)
    else:summary=None
    result=dict(submission=key+'.optiland.json',sha256=digest,eligible=True,official=True,score=data['score'],
         autocorrelation=d['score'][0],max_mtf_difference=delta,max_mtf_difference_dense=delta2,independent_check=mech,
         min_mtf_20_intermediate=float(np.min(np.array(diag['mtf'])[:,:,1])),reverse=summary,
         stop_face=j,stop_radius=R,coated_annulus_width=mech.get('annulus_width',float(radii[j^1]-R)))
    Path('runs/'+key+'_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print('validated',key,result['score'],digest,flush=True)

def inspect(key):
    s,j,R=get(key)
    P=np.column_stack((np.zeros(2001),np.linspace(-1.,1.,2001)))
    for w in range(3):
        try:
            detail=reverse(s,j,R,30.,w,P)
            ct=detail['cos_transmitted']
            print(key,w,'cosine',min(ct),'at',np.argmin(ct),detail['worst_pupil'][np.argmin(ct)],'third rear',ct[5],flush=True)
        except (ArithmeticError,AssertionError,ValueError)as ex:print('fail',key,w,str(ex)[:85])
if __name__=='__main__':
    if sys.argv[1]=='inspect':
        for key in sys.argv[2:]:inspect(key)
    else:check(sys.argv[1])

