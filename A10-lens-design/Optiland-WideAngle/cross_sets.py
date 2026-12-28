"""Cross front, middle and rear glass blocks using a locally matched optical start.

Every combination includes real catalog indices and absorption, with only the
nearest tested linearized branch furnishing the geometric initial guess.
"""
from model import *
from itertools import product
from pathlib import Path
import csv
known=json.loads(Path('runs/bulk_power.json').read_bytes())['known']
alpha=np.array([known.get(name,[np.nan]*3) for name in names])
calibrations=['ct2','ctt','grey204','cf9','clear109','grey99','cf2','cft']


def construct(out,slotchoices,parents=calibrations,cut=None):
    sets=[np.array([names.index(a)for a in d]) for d in slotchoices]
    I=np.asarray(list(product(*sets)))
    assert I.ndim==2 and I.shape[1]==8 and np.isfinite(alpha[I]).all()
    assumed=G[I]
    best=np.full(len(I),np.inf);chosen=np.full(len(I),-1)
    Z=np.zeros((len(I),33));mo=np.empty(len(I));reg=np.empty(len(I))
    for pos,src in enumerate(parents):
        with np.load('models/'+src+'_absorb.npz')as d:
            idx=d['I']
            H=np.column_stack([(coords[I]-coords[idx]).reshape(-1,24),
                (alpha[I]-alpha[idx]).reshape(-1,24),np.ones(len(I))])
            movement=np.linalg.norm(coords[I]-coords[idx],axis=(1,2))
            for j in [0,1,2]:
                T=d['T'+str(j)];Q=d['Q'+str(j)]
                a=H@T.T;pred=np.linalg.norm(H@Q.T,axis=1)**2
                jump=np.max(abs(a),axis=1)
                risk=pred+1.2e-5*jump**2+4.e-6*movement**2
                take=risk<best
                best[take]=risk[take];chosen[take]=pos;mo[take]=jump[take];reg[take]=j
                factor=np.minimum(1.,1.6/np.maximum(.001,jump))
                Z[take]=transfer(d['x'][:33]+a[take]*factor[take,None],np.full_like(assumed[take],1.65),assumed[take])
    assert np.min(chosen)>=0
    if cut is not None:
        ix=np.argsort(best)[:cut]
    else:ix=np.arange(len(I))
    print('sets',len(I),'selected',len(ix),'parent counts',np.bincount(chosen[ix]),'step quantiles',np.quantile(mo[ix],[.2,.5,.9,.99]))
    with open('runs/'+out+'_seed.csv','w',newline='')as h:
        writer=csv.writer(h)
        writer.writerow(['index','source','regularizer','trust_score','peak_step','materials'])
        for k,j in enumerate(ix):writer.writerow([k,parents[chosen[j]],int(reg[j]),best[j],mo[j],' + '.join(names[i]for i in I[j])])
    np.savez('models/'+out+'_seed.npz',I=I[ix],z=Z[ix],risk=best[ix],jump=mo[ix],parent=chosen[ix],labels=parents)


def crossed():
    slots=[
        ['SUMITA:K-LaFK58','SUMITA:K-LaFK65','MISC:Rubin-grey'],
        ['SCHOTT:LASF35','HOYA:TAFD30','CDGM:H-ZLAF68C','CDGM:H-ZLAF68B','HOYA:TAFD55'],
        ['HOYA:TAFD65'],['HOYA:FDS16-W'],
        ['SCHOTT:LITHOTEC-CAF2','SUMITA:K-FIR97UV','OHARA:S-FPL53'],
        ['SUMITA:K-PSFn2'],
        ['SUMITA:K-PSFn215','OHARA:L-BBH1'],
        ['HIKARI:J-LASFH22','OHARA:S-YGH52','HOYA:TAFD30','HOYA:TAF5']]
    construct('cross1',slots)


def train(src,out,preset):
    from sector_fit import record,spec
    d=np.load('models/'+src+'_seed.npz')
    rows=np.arange(len(d['I']))
    record(out,d['z'],d['I'],spec(preset),rows,'main',N=128)


if __name__=='__main__':
    if len(sys.argv)==1:crossed()
    else:train(*sys.argv[1:4])
