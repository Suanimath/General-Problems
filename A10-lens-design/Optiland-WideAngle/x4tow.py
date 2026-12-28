"""Carry a discrete spectral proposal along a cosine-limited spherical stop."""
from x4safe import *
from x4carry import track
from x4path import W,transfer

def tow(menu,prefix,j,cosine,floor,n=4,m=5):
    tag=prefix+str(j)
    assert tag.startswith('x4')
    if Path('runs/'+tag+'_tow.json').exists():return
    t0=time.monotonic()
    data=np.load('models/'+menu+'.npz')
    key=str(data['ref']);idx=data['I'][j];base=data['base']
    job,y=setup13(key,float(cosine),float(floor))
    x=np.r_[base,alpha[job.I].ravel()]
    target=np.r_[base[:35],coords[idx].ravel(),alpha[idx].ravel()]
    s,info=track(job,x,target,n=n,m=m,start=.24,maxiter=75)
    if info['fraction']>.999999:
        assert np.max(abs(s[35:]-target[35:]))<1.e-8
        z=transfer(s[:33],W,G[idx]);nominal=optical(z,idx,13,*s[33:35])
        d=mtf(nominal,128)
        info.update(estimate=d['score'][0],T_min=float(np.min(d['absorption_only_transmission'])))
        save(tag,z,idx,13,*s[33:35],predicted=info['loss'],gap=.0003,margin=info['slack'])
    info.update(src=key,cosine=cosine,floor=floor,menu=menu,index=j,seconds=time.monotonic()-t0,
                source_ids=[names[i]for i in idx],prediction=float(data['info'][j,1]))
    Path('runs/'+tag+'_tow.json').write_text(json.dumps(info,indent=1)+'\n')
    print(tag,menu,j,round(info['fraction'],5),info.get('estimate'),info.get('T_min'),info['evaluations'],round(info['seconds'],2),flush=True)
if __name__=='__main__':
    for spec in sys.argv[1:]:
        menu,prefix,c,f,rows=spec.split(':')
        for j in map(int,rows.split(',')):
            try:tow(menu,prefix,j,float(c),float(f))
            except (ArithmeticError,ValueError,AssertionError)as exc:print('failure',prefix,j,str(exc)[:80],flush=True)

