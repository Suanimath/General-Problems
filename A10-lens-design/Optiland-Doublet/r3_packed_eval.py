"""Use original prescription scoring after device ranking with a reduced pupil."""
from r3_glass import *
from r3_gapwindow import reference
from r3_outcome import certify
from base import measure,grid
from hashlib import sha256


def one(name):
    f=Path('runs/'+name+'.npz')
    d=read(f.with_suffix('.json'))
    assert d['file']==sha256(f.read_bytes()).hexdigest()
    with np.load(f)as arr:a={k:arr[k]for k in arr.files}
    ref=Path('runs/'+d['source']+'.npz')
    rd=read(ref.with_suffix('.json'))
    assert d['input']==rd['file']==sha256(ref.read_bytes()).hexdigest()
    assert d['device']==rd['device']
    src=read('runs/r3fastCheck.json');assert d['kernel']==src['kernel']
    tables={str(o['n']):o['slots']for o in src['checks']}
    with np.load(ref)as refarr:
        assert all(np.array_equal(refarr[k],a[k])for k in ['index','value'])
        original=refarr['stage']
        origpair=refarr['pair'][0]
    p=reference()
    if rd['order']:p=p[:,::-1].copy()
    assert sha256(p.tobytes()).hexdigest()==rd['pairs']
    sel=a['stage'];sub=a['sel']
    assert len(sel)==d['first']==d['budget']['main']and len(sub)==d['budget']['polished']
    assert len(a['index'])==len(a['value'])==rd['screen_cap']==4096
    assert np.array_equal(sel,np.argsort(a['cost'],kind='stable')[:len(sel)])
    sc=np.where(a['live'],a['merit']+np.maximum(a['v'],0.)**2*1.e4,np.inf)
    assert np.array_equal(np.sort(sub),np.sort(np.argsort(sc,kind='stable')[:len(sub)]))
    assert np.array_equal(p[a['index'][sel[sub]]],a['pair'])
    assert np.max(abs(a['z'][:,8]-.999997))<2.e-9
    N=[9*n[0]*n[1]if isinstance(n,list)else tables[str(n)]for h,n,*other in d['stages']]
    dense=2*9*len(grid(5)[0])
    if d['mode']in (0,3):
        after=9*(sum(11*j*len(grid(n)[0])for n,_,j in d['polish'])+len(grid(5)[0]))
    else:after=dense+sum((j+1)*tables[str(n)]for n,j,*other in d['polish'])
    counts=[len(a['index'])*N[0],len(sel)*sum(u*(t[0]+1)for u,t in zip(N,d['stages'])),len(sel)*dense,len(sub)*after]
    assert counts==d['budget']['slots']and sum(counts)==d['budget']['total']
    assert sum(counts)==25919136 if d['mode']>=2 else sum(counts)<25919136
    good=a.get('checked',np.ones(len(sub),bool))&(a['viol']<=0.)
    assert good.sum()==d['eligible']and good[0]and a['r'][0]==np.min(a['r'][good])
    e=[]
    for i in np.flatnonzero(good):
        q=a['z'][i];g=a['pair'][i]
        u,v,_=measure(q,g,10,5,0.)
        e.append([abs(u-a['r'][i])/(1.+u),abs(v-a['viol'][i])/(1.+abs(v))])
    ne=np.max(e,axis=0);assert np.max(ne)<1.e-6
    w=certify(name+'_locked',a['z'][0],a['pair'][0],10)
    assert w['eligible']and abs(w['score']-d['best'])<1.e-8
    return dict(name=name,mode=d['mode'],source=d['source'],slots=sum(counts),winner=w,
                order=rd['order'],law=rd['law'],proposal=rd['mode'],compared=len(e),
                common_first=len(np.intersect1d(original,sel)),same_pair=bool((origpair==a['pair'][0]).all()),
                host_error=ne.tolist(),raw_file=d['file'],raw_input=d['input'],
                seconds=d['rank_s']+d['opt_s'],baseline_s=rd['rank_s']+rd['opt_s'])


def run(tag='r3packed',src='r3pv',methods='12',codes='all'):
    ref={d['tag']:d for d in read('runs/'+src+'_audit.json')}
    out=[];stats=[]
    for m in methods:
        rows=[]
        for key,u in ref.items():
            code=key.split('_')[-1]
            if codes!='all'and code not in codes.split(','):continue
            v=one(tag+m+'_'+code)
            assert v['raw_input']==u['file'] and v['source']==key
            s=u['winner']['score']
            v.update(reference=s,delta=v['winner']['score']-s)
            rows.append(v)
            print(v['name'],v['winner']['score'],v['delta'],v['same_pair'],v['compared'])
        out.extend(rows)
        for side in (0,1):
            cells=[v for v in rows if v['order']==side]
            if not cells:continue
            b=np.array([v['reference']for v in cells])
            y=np.array([v['winner']['score']for v in cells])
            r=y-b
            stats.append(dict(method=int(m),order=side,count=len(b),baseline=float(np.mean(b)),score=float(np.mean(y)),
                best=float(np.min(y)),median_relative=float(np.median(r/b)),mean_relative=float(np.mean(r/b)),
                wins=int(np.sum(r<-1.e-9)),ties=int(np.sum(abs(r)<=1.e-9)),losses=int(np.sum(r>1.e-9)),
                seconds=float(np.sum([v['seconds']for v in cells])),baseline_s=float(np.sum([v['baseline_s']for v in cells]))))
            print(stats[-1])
    doc=dict(cases=out,stats=stats,max_error=max(abs(v['winner']['delta'])for v in out),
             checked=sum(v['compared']for v in out))
    Path('runs/'+tag+'_audit.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')


def cold(src,key):
    info=read('runs/'+src+'.json')
    assert info['physical_hash']==sha256(Path('runs/'+src+'.npz').read_bytes()).hexdigest()
    arr=np.load('runs/'+src+'.npz')
    row=certify(key,arr['z'][0],arr['pair'][0],10)
    assert row['eligible'] and abs(row['score']-info['metadata']['best'])<1.e-8
    result=dict(locked=row,files={})
    if 'identical_to'in info:
        other=info['identical_to']+'_locked'
        for suf in ('.optiland.json','.report.json'):
            a,b=[Path('models/'+k+suf).read_bytes()for k in (other,key)]
            before,after=[('"name": "Achromatic doublet '+k+'"').encode() for k in (other,key)]
            assert a.count(before)==b.count(after)==1
            assert a.replace(before,after)==b
            result['files'][suf]=dict(sha256=sha256(b).hexdigest(),other=sha256(a).hexdigest(),
                       same=a==b,identical_except_design_name=True)
        assert info['physical_hash']==sha256(Path('runs/'+info['identical_to']+'.npz').read_bytes()).hexdigest()
        result['identical_search_sha256']=info['physical_hash']
    print(result)
    Path('runs/'+src+'_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if sys.argv[1:2]==['cold']:cold(*sys.argv[2:])
    else:run(*sys.argv[1:])

