"""Optimizing uniform angular coverage, throughput and a realizable aperture bevel."""
from branch_vertex import Annular
from optimize import *
from precheck import precheck
from polish import run,loss
from shadow import labels
import branch_cone

primary=(0,10,20,30)


class Angular(Annular):
    def __init__(self,I,fraction=0.,blue=0.,tip=.02001,profile='field'):
        self.beta=fraction
        fields=tuple(range(0,31,5)) if fraction>0 else primary
        width=np.ones(len(fields));width[[0,-1]]=.5
        self.weight=np.array([(1-fraction)*(t in primary) for t in fields])+fraction*4*width/width.sum()
        assert abs(self.weight.sum()-4.)<1e-13
        self.floor=blue
        tight=profile=='tight'
        super().__init__(I,4,fields=fields,gap=.05001,margin=.003)
        self.full_stop=False
        self.stop_clearance=tip
        self.cap_limit=.9991 if tight else .995
        self.dlimit=.019991
        self.extras=tuple(sorted(set(np.arange(.125,30.01,.125))-set(fields)))

    def evaluate(self,x,n,m):
        r,g,M=super().evaluate(x,n,m)
        # r consists of a bandwidth residual per field and orientation,
        # followed by phase residuals grouped by field, colour and orientation.
        if self.beta:
            N=len(self.fields)
            w=np.sqrt(self.weight)
            scale=np.r_[np.repeat(w,2),np.repeat(w,(len(r.v)-2*N)//N)]
            r=r*scale
            assert abs(loss(r)-np.mean(self.weight[:,None]*(1.-M.v)**2)*N/4)<1.e-10
        if self.floor:
            a=geom(x,self.I,4)
            nodes=grid(1)[1:-3]
            q=np.array([raw(a.v,4,self.idx[0],self.absorb[0],t,nodes[:,:2].copy(),6) for t in primary])
            # Geometry variables only. Use the same F-line ray integration
            # as the optimizer's energy denominator and check on 256 later.
            t=convert(q,a)
            g=cat([g,((t[:,:,5]*2.).exp()*nodes[:,2]).sum(1)-self.floor])
        return r,g,M


def fit(src,key,beta=0.,floor=0.,profile='field'):
    z,I=load(src)
    job=Angular(I,beta,floor,profile=profile)
    job.hold_nominal=True
    E,F=23.52015,3.80005
    x=np.r_[z,E,F]
    steps=[(5,6,34),(7,8,36),(8,10,28)]
    for n,m,it in steps:
        x=run(job,x,n,m,it,E-1e-8,F-1e-8,0)
    r,g,M=job.evaluate(x,n,m)
    constraint_names=labels(job)+([f'T_F_{u}' for u in primary] if floor else [])
    assert len(g.v)==len(constraint_names)
    save(key,x[:33],I,4,E,F,predicted=loss(r),margin=float(g.v.min()),gap=job.gap)
    d=report(key,256)
    checks={k:float(v) for k,v in precheck(get(key,False),angles=np.arange(481)*.0625,nr=180).items()}
    witness=branch_cone.certificate(key)
    q=dict(key=key,src=src,preset=profile,fields=job.fields,weights=job.weight.tolist(),beta=beta,
        range=steps,blue=floor,reserve=[job.gap,job.margin,job.stop_clearance,job.dlimit,E,F],
        cap_limit=job.cap_limit,flat_support=False,slack=float(g.v.min()),apex=.0006,
        checks=checks,active=[constraint_names[j] for j in np.flatnonzero(g.v<5.e-7)],
        estimate=d['score'][0],T_min=float(np.min(d['absorption_only_transmission'])),
        T_mean=float(np.mean(d['absorption_only_transmission'])),score_predicted=loss(r))
    q['candidate']=bool(q['slack']>-1e-6 and checks['air']>.05 and checks['max_d']<.02 and checks['minL']>0
        and checks['ttl']<80 and checks['edge']>1 and checks['center']>2 and q['T_min']>=floor-.0001
        and min(witness['previous_lower_bound'],witness['next_lower_bound'])>.02)
    Path('runs/'+key+'_envelope.json').write_text(json.dumps(q,indent=2,allow_nan=False)+'\n')
    print('aperture',key,q['candidate'],q['estimate'],q['T_min'],q['T_mean'],checks['air'],flush=True)


if __name__=='__main__':
    os.environ['BRANCH_APEX']='.0006'
    for spec in sys.argv[1:]:
        src,key,beta,floor,profile=spec.split(':')
        try:fit(src,key,float(beta),float(floor),profile)
        except (ArithmeticError,ValueError,np.linalg.LinAlgError) as e:print('failed',key,e)

