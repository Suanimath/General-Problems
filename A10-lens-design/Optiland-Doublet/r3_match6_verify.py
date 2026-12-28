"""Independent stages, sign classification and locked scores."""
from r3_outcome import *


def run(tag='r3match6'):
    q=json.loads(Path('runs/'+tag+'.json').read_text());a=np.load('models/'+tag+'.npz')
    out=[]
    for j,m in enumerate(q['arms']):
        z,i,s=[a['initial_'+k][j]for k in ('z','i','s')]
        ih=i.astype(np.int64)if m['label']=='split'else i.astype(np.int32)
        sh=s.astype(np.int64)if m['label']=='split'else s.astype(np.int32)
        assert sha256(z.tobytes()+ih.tobytes()+sh.tobytes()).hexdigest()==m['seed_sha256']
        assert np.all((V[i[:,0]]>V[i[:,1]])==bool(m['reverse']))
        for idx in range(3):
            h=a['rank'+str(idx)][j]
            assert np.array_equal(i[h],a['i'+str(idx)][j])and np.array_equal(s[h],a['s'+str(idx)][j])
            if idx<2:
                best=np.argsort(a['c'+str(idx)][j],kind='stable')[:q['stages'][idx+1][0]]
                assert np.array_equal(h[best],a['rank'+str(idx+1)][j])
        k=m['best'];assert k==np.argmin(np.where(a['v'][j]<=0.,a['rms'][j],np.inf))
        p=a['i'][j,k]
        key=tag+'_w'+str(j)
        why=sign(z[m['step0_rank']],p)
        result=certify(key,a['z'][j,k],p,a['s'][j,k])
        if result['eligible']:
            assert abs(result['rms_um']-m['proxy_rms'])<1.e-7
        out.append(dict(**m,start_sign=why,evaluation=result))
    Path('runs/'+tag+'_locked.json').write_text(json.dumps(out,indent=2)+'\n')
    for row in out:print(row['label'],row['reverse'],row['evaluation']['score'])


if __name__=='__main__':run(*sys.argv[1:])
