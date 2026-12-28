"""Search discrete pairs through four optical targets, not by perturbing
a saved prescription. Use a separate quota per surface-sign pattern.
"""
from r3_seed import table,nodes,cp,G,grid,load,measure,names,V,np,Path,pace,allpairs,time,sys,json
import hashlib

source='\n'.join(Path(j).read_text()for j in ('model.cpp','r3_sextic.cu','r3_split.cu','r3_generate.cu'))
mod=cp.RawModule(code=source,options=('--std=c++17','--prec-sqrt=true','--prec-div=true'))
F=100.99995


def generate(p,r,style,goal):
    pace(cp)
    B=len(p)
    assert p.flags.c_contiguous and p.dtype==cp.int32
    assert r.flags.c_contiguous and r.shape==(B,6) and r.dtype==cp.float64
    out=cp.empty((B*6,21))
    code=cp.empty(B*6,dtype=cp.int32)
    mod.get_function('synth6')(((B+63)//64,),(64,),(table,p,r,np.int32(B),np.int32(style),goal,nodes,code,out))
    return code,out


def check():
    data=json.loads(Path('runs/r3targets.json').read_text())
    key=[];infos=[];pairs=[];z0=[]
    for a in data['fixtures']:
        z,p,slot=load(a['key'])
        assert slot==10
        scale=F/(100.+z[8]);z[:3]/=scale;z[3:6]*=scale
        key.append(a['key']);pairs.append(p);z0.append(z)
        infos.append(a['momenta'][::2]+sum(a['targets'],[]))
    codes,values=generate(cp.asarray(pairs,dtype=cp.int32),cp.asarray(infos),-1,cp.zeros(4))
    picks=cp.flatnonzero(codes>=6)
    row=values[picks].get()
    ids=picks.get()//6
    res=[]
    for j,k in enumerate(key):
        hits=row[ids==j]
        if len(hits)==0:
            print('outside initial filters',k,codes[6*j:6*j+6])
            res.append(dict(key=k,matched=False));continue
        d=np.max(abs(hits[:,:6]-z0[j][:6]),axis=1)
        v=hits[d.argmin()]
        score,_,info=measure(v[:9],pairs[j],10,12,0.)
        err=[d.min(),abs(score-v[10]),abs(info[10]-v[12])]
        assert max(err)<2.e-6,(k,err)
        res.append(dict(key=k,matched=True,difference=list(err)))
    assert res[0]['matched'] and sum(int(q['matched'])for q in res)>=11
    print('confirmed',sum(int(q['matched'])for q in res),'fixtures')
    return res


def retain(row,cap):
    if not len(row):return row
    j=np.argsort(row[:,9],kind='stable')
    sign=row[j,23].astype(int)
    keep=np.arange(len(j))<cap
    # Take additional candidates if the usual sign ordering dominates.
    for u in range(16):
        ix=np.flatnonzero(sign==u)
        keep[ix[:max(1,cap//4)]]=True
    return row[j[keep]]


def pack(tag,rows,stats):
    v=np.concatenate(rows)
    z=v[:,:9].copy();pair=v[:,21:23].astype(np.int32);s=v[:,20].astype(np.int32)
    np.savez_compressed('models/'+tag+'_seeds.npz',z=z,i=pair,s=s,rows=v)
    stats['kept']=len(v)
    Path('runs/'+tag+'.json').write_text(json.dumps(stats,indent=2)+'\n')


def run(tag='r3g6',count=18,step=1,cap=384,seed=8367,which=-1,devicebatch=65536):
    start=time.monotonic()
    fixtures=check()
    data=json.loads(Path('runs/r3targets.json').read_text())['fixtures']
    doc=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),check=fixtures,
             seed=seed,stride=step,cap=cap,orders=[],devicebatch=devicebatch)
    result=[]
    for rev in ([0,1]if which<0 else [which]):
        key='r2reverse' if rev else 'r3focus'
        goal=cp.asarray(sum(next(t['targets']for t in data if t['key']==key),[]))
        pairs=allpairs()[::step,::(-1 if rev else 1)].astype(np.int32,order='C')
        pool=cp.asarray(pairs)
        meta=dict(reversed=rev,target_source_for_styles_8_9=key,pairs=len(pool),
              sha256=hashlib.sha256(pairs.tobytes()).hexdigest(),passes=[])
        doc['orders'].append(meta)
        for num in range(count):
            mode=num%18;runseed=seed+10000*rev+num
            if num>=18 and mode==13:continue
            random=cp.random.RandomState(runseed)
            hist=np.zeros(22,dtype=np.int64);top=[]
            for j in range(0,len(pool),devicebatch):
                p=pool[j:j+devicebatch]
                code,out=generate(p,random.random_sample((len(p),6)),mode,goal)
                stage=code.get()
                hist+=np.bincount(stage,minlength=22)
                ii=np.flatnonzero(stage>=6)
                if not len(ii):continue
                vals=out[cp.asarray(ii)].get()
                a=np.column_stack((vals,pairs[j+ii//6],stage[ii]-6,ii%6,np.full(len(ii),num)))
                top.append(retain(a,cap))
            assert hist.sum()==6*len(pool)
            row=dict(style=mode,seed=runseed,counts=hist.tolist(),retained=0)
            if top:
                keep=retain(np.concatenate(top),cap)
                result.append(keep)
                row.update(minimum=keep[0,9],raw=keep[0,10],
                           first_pair=[names[int(t)]for t in keep[0,21:23]],retained=len(keep))
            print(tag,rev,num,mode,'physical',hist[6:].sum(),'kept',row['retained'],'best',row.get('minimum'),'dt',round(time.monotonic()-start,2))
            meta['passes'].append(row)
            if result and (num%6==5 or num==count-1):
                doc.update(elapsed=time.monotonic()-start)
                pack(tag,result,doc)


if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
