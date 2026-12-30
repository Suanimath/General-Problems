"""Joint geometry and real catalogue search with an unwrapped-phase bootstrap.
Only the final ordinary complex OTF can be ranked. See W6.md.
"""
import argparse
from pathlib import Path
import time
from w6gpu import cp, get, QKEYS, NV, getstate, pulse, ident, save, upload, read, flat, lens
from w6opt import Solver
from w6search import book

def dumpq(a):
    return [dict(zip(QKEYS,get(t))) for t in a]

def probe(eng,x,kind):
    eng.K('setguide',(1,),1,kind)
    r,c,q=eng.evaluate(x)
    chk=cp.empty((len(x),2))
    eng.K('rescheck',(len(x),),256,r,q,chk)
    pulse()
    return q,[get(line) for line in chk]

def opensplit(eng,seeds,src,a,doc):
    curves=upload([-.045,-.020,.00007,.014,.028,.042,.056,.070,.084,.098,.105,.112,
                   .119,.126,.133,.140,.147,.154,.161,.168])
    n=len(curves)
    trial=cp.empty((n*len(src),NV));diag=cp.empty((len(trial),9))
    eng.K('split34',(len(trial),),1,seeds,curves,n,a.abc,trial,diag)
    base,bchk=probe(eng,trial,0)
    guide,gchk=probe(eng,trial,2)
    final=cp.empty((len(src)*a.picks,NV));idx=cp.empty(len(final))
    eng.K('splitpick',(len(src),),1,trial,guide,n,a.picks,final,idx)
    pulse()
    pick=get(idx)
    doc['split']=dict(naive=dumpq(base),guide=dumpq(guide),matrices=[get(s) for s in diag],
                      diagnostic_columns='c5 c6 gap t4 t6 Adiff Bdiff Cdiff Ddiff'.split(),picks=pick,
                      residual_tests=[bchk,gchk])
    print('split',pick,flush=True)
    return final,[s['glass'] for s in src for _ in range(a.picks)]

def glass_change(eng,seeds,src,a,doc):
    # Source can be a continuous lens, but every target is a literal
    # catalogue record. Use a previous GPU shortlist without re-ranking.
    pool=[x for x in read(a.pool)['proposals'] if x['anchor']==a.source[0]]
    labels,cat=book()
    group=pool[a.offset:a.offset+a.picks]
    if not group:raise ValueError('No entries in the requested GPU shortlist')
    if any(v['anchor']!=a.source[0] for v in group) or len(src)!=1:
        raise ValueError('Pool and anchor do not match')
    if any(None in row['glass'] for row in group):raise ValueError('Unresolved glass')
    d=cp.asarray([[labels.index(v) for v in row['glass']] for row in group],cp.int32)
    b=len(group)
    out=cp.empty((b,NV))
    if a.schur:
        if any('schur' not in row for row in group):raise ValueError('Missing switched response')
        out=upload(flat([lens(x['schur']) for x in group])).reshape(b,NV)
    else:
        eng.K('startpool',(b,),1,seeds,cat,d,out)
    doc['catalogue']=group
    return out,[g['glass'] for g in group]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['KWp3'])
    p.add_argument('--air',action='store_true')
    p.add_argument('--abc',type=int,choices=[0,1],default=1)
    p.add_argument('--pool')
    p.add_argument('--schur',action='store_true')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--picks',type=int,default=4)
    p.add_argument('--survey',action='store_true')
    p.add_argument('--steps',type=int,default=14)
    p.add_argument('--polish',type=int,default=22)
    p.add_argument('--limit',type=float,default=.65)
    p.add_argument('--modes',nargs='+',type=int,choices=[0,1,2],default=[0,2])
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    if a.air and a.pool:raise ValueError('Specify one structural change')
    print('W6 guide',ident(),a,flush=True)
    t0=time.monotonic()
    src=[getstate(k) for k in a.source]
    extra=('w6open.cuh',) if a.air else ('w6glass.cuh','w6pool.cuh') if a.pool else ()
    eng=Solver(guide=True,air=a.air,extra=extra)
    seeds,_=eng.init(src)
    doc=dict(device=ident(),settings=vars(a),warmups=[],runs=[],official=False)
    if a.air:
        seeds,glass=opensplit(eng,seeds,src,a,doc)
    elif a.pool:
        seeds,glass=glass_change(eng,seeds,src,a,doc)
    else:
        glass=[s['glass'] for s in src]
    if any(None in row for row in glass):
        raise ValueError('Each final lens needs eight real materials')
    for k in (0,1,2):
        q,chk=probe(eng,seeds,k)
        doc['warmups'].append(dict(mode=k,quality=dumpq(q),tests=chk))
        print('initial',k,[(r['proxy'],r['bad'],r['slack']) for r in dumpq(q)],flush=True)
    save(a.out,doc)
    if a.survey:return
    for mode in a.modes:
        x=seeds.copy()
        rec=dict(mode=mode,stages=[])
        for j,(kind,steps,radius,eta,minimum) in enumerate((
          (mode,a.steps,a.limit,1.e-5,1.e-8),
          (1 if mode else 0,a.steps,a.limit,3.e-7,2.e-10),
          (0,a.polish,.35,8.e-8,1.e-13))):
            eng.K('setguide',(1,),1,kind)
            best,bq,log=eng.epoch(x,steps,radius,eta,minimum)
            if j!=2:
                qc,check=probe(eng,x,0)
                rec['stages'].append(dict(mode=kind,steps=steps,final_complex=dumpq(qc),
                         last_history=[get(r) for r in log[-1]],residual_test=check))
                print('warm',kind,[(s['proxy'],s['slack']) for s in dumpq(qc)],flush=True)
        # Retain only the archive of the complex-OTF stage, for both arms.
        rec.update(eng.report(x,best,bq,log))
        for row,ids in zip(rec['rows'],glass):row['glass']=ids
        doc['runs'].append(rec)
        doc['wall_s']=time.monotonic()-t0
        win=rec['winner']
        print('end',mode,win,[(r['quality']['proxy'],r['quality']['slack']) for r in rec['rows']],flush=True)
        if win!=-1:
            row=rec['rows'][win]
            lead=dict(row['best'],glass=glass[win],air34=a.air,stop_surface=6 if a.air else 5,
                     quality=row['feasible_quality'],physical_stop=True,source=a.out)
            save(Path(a.out).with_suffix('.'+str(mode)+'.json'),lead)
        save(a.out,doc)
if __name__=='__main__':main()
