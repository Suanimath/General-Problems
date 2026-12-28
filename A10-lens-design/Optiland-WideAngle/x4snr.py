"""Independent photon-limited counterpoint to the normalized tournament MTF.

Use equal incident photon counts for the three wavelengths, an ideal
uniform detector and bulk absorption alone. Keep all colors registered
against the d-line chief ray before summing the complex transfer functions.
This does not change the official metric or estimate real camera throughput.
"""
from x4glue import actual
from optical import *
import csv

def assess(key,N=256):
    cfg=json.load(open('models/'+key+'.json'))
    s,stop,radius=actual(key);E,a,X=para(s,stop)
    pix,mask=pixels(N)
    probes=np.array([[0,0],[0,1],[0,-1],[1,0],[-1,0]],float)
    p=np.vstack((probes,pix))
    nu=(20.,40.,80.,100.)
    fields=(0,10,20,30)
    T=np.zeros((4,3))
    O=np.zeros((4,3,2,len(nu)),complex)
    for j,t in enumerate(fields):
        for w in (1,0,2):
            rays=beam(s,stop,radius,t,w,p)
            if w==1:ref=rays[0,:2]
            A=rays[5:,5]
            T[j,w]=np.mean(A*A)
            phi=2.*np.pi*path(rays[5:],rays[0],X)/wl[w]
            P=np.zeros((N,N),complex);P[mask]=A*np.exp(1j*phi)
            for k,d in enumerate((rays[1,3]-rays[2,3],rays[3,2]-rays[4,2])):
                for i,f in enumerate(nu):
                    Z=correlate(P,k,(N-1)*f*wl[w]/abs(d))
                    if d>0.:Z=Z.conjugate()
                    O[j,w,k,i]=Z*np.exp(-2j*np.pi*f*(rays[0,1-k]-ref[1-k]))
    M=abs(O.mean(1))
    ratio=T.mean(1)
    Ms=abs((O*T[:,:,None,None]).mean(1))/ratio[:,None,None]
    # With a uniform spread of sinusoidal phases and unit incident flux,
    # d^2 KL / d contrast^2 at zero contrast is T_eff * M^2 / 2.
    info=ratio[:,None,None]*Ms**2/2.
    score=np.mean((1.-M[:,:,0])**2)
    ref=Path('models/'+key+'.report.json')
    judged=False
    if ref.exists():
        rep=json.loads(ref.read_text())
        assert rep['official']and rep['eligible']and abs(score-rep['score'])<1.e-10
        judged=True
    data=dict(key=key,judged=judged,material3=cfg['ids'][2],material8=cfg['ids'][7],N=N,fields=fields,
        frequency=nu,score=score,bulk=T.tolist(),minimum_bulk=T.min(),mean_bulk=T.mean(),
        equal_colour_MTF=M.tolist(),photon_weighted_MTF=Ms.tolist(),information=info.tolist(),
        information_average=info.mean((0,1)).tolist(),information_minimum=info.min((0,1)).tolist())
    return data

def run(dst,*keys):
    assert dst.startswith('x4')and len(keys)>=2 and all(x.startswith(('x4','s4'))for x in keys)
    results=[]
    for key in keys:
        data=assess(key)
        if not results:baseline=np.array(data['information_average'])
        data['relative_exposure']=(baseline/np.array(data['information_average'])).tolist()
        print(key,data['score'],data['mean_bulk'],data['information_average'][0],data['relative_exposure'][0],flush=True)
        results.append(data)
    note=dict(reference=keys[0],assumption='Equal incident photons at F d C. Unit detector response and only bulk optical absorption. Known phase, weak sinusoid, Poisson noise averaged over one period.',records=results)
    Path('runs/'+dst+'_snr.json').write_text(json.dumps(note,indent=1)+'\n')
    with open('runs/'+dst+'_snr.csv','w',newline='')as fp:
        w=csv.writer(fp)
        w.writerow(['key','judged','score_256','glass_3','glass_8','mean_bulk','minimum_bulk','lp_mm','mean_information','min_information','relative_input_for_equal_mean_information'])
        for r in results:
            for k,f in enumerate(r['frequency']):
                w.writerow([r['key'],r['judged'],r['score'],r['material3'],r['material8'],r['mean_bulk'],r['minimum_bulk'],f,
                    r['information_average'][k],r['information_minimum'][k],r['relative_exposure'][k]])
if __name__=='__main__':run(*sys.argv[1:])
