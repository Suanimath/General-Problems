"""Numerical cross-checks for the six-slot material report, without rerunning searches."""
from q4_curv import *
from q4_spectral import identity,card
from q4_superpose import link,mat
from scipy.stats import spearmanr
def main():
    ref=dict(np.load('models/q4loc11.npz'))
    u=dict(np.load('models/q4curv.npz'))
    assert len(catalogue)==1501
    M,R,E,RG=reduced(ref)
    assert E[0]>0. and np.linalg.eigvalsh(R)[0]<-.1
    assert np.linalg.norm(M-u['M'])<1.e-9
    assert np.max(abs(ref['C'][ref['act']]@M))<1.e-8
    for key,n in [('q4pv3',3),('q4pv4',0),('q4pv5',0),('q4pv6',0),('q4pv7',0)]:
        d=read('runs/'+key+'.json')
        assert d['complete'] and d.get('unresolved',0)==0 and d.get('valid',0)==n
    for name,desired in [('q4trust4',1),('q4trust5',0)]:
        d=read('runs/'+name+'.json')
        assert d['complete']
        a=np.load('models/'+d['anchor']+'.npz')
        b=np.load('models/'+d['source']+'.npz')
        z=np.load('models/'+name+'.npz')
        I=z['I'];score=z['score'];second=z['correction_squared']
        assert d['leaves']==len(I)
        top=score.argmin()
        rng=np.random.default_rng(2026)
        j=np.r_[top,rng.integers(len(I),size=256)]
        X=(h[I[j]]-a['x'][25:].reshape(6,3)).reshape(-1,18)
        Q=b['Q'];p=features(X)
        val=np.linalg.norm(np.c_[np.ones(len(X)),X,p]@Q.T,axis=1)**2
        assert np.max(abs(score[j]-val))<1.e-10
        assert np.max(abs(second[j]-np.linalg.norm(p@Q[:,19:].T,axis=1)**2))<1.e-10
        assert np.all((X*X).sum(1)<=d['rm']**2+2e-8)
        assert np.all(np.linalg.norm(X@b['M'][:23].T,axis=1)**2<=d['rz']**2+2e-8)
        keep=(score<=d['rms']**2+1.e-8)&(second<=d['rk']**2+1.e-11)
        assert int(keep.sum())==desired==d['accepted']
        print(name,len(I),int(keep.sum()),np.sqrt(score.min()))
    for label in ['q4bench1','q4bench2']:
        a=np.load('models/'+label+'.npz');d=read('runs/'+label+'.json')
        good=a['keep'];r=a['r'][good]
        assert np.array_equal(good,a['g']>=-d['tol'])
        for key in ['fixed','switch','residual','cubic']:
            v=a[key][good];q=d['stats']['good']['metrics'][key]
            median=np.median(abs(np.sign(v)*np.sqrt(abs(v))-r))
            rho=spearmanr(v,r).statistic
            assert abs(median-q['median_abs_error_um'])<1.e-12 and abs(rho-q['rho'])<1.e-12
        print(label,len(r),len(good))
    for label in ['q4specA','q4specB','q4specC']:
        s=np.load('models/'+label+'.npz')
        a=np.load('models/'+str(s['anchor'])+'.npz')
        z=a['x'];_,g=unpack(z)
        count=0;largest=0.
        for k in (1,3,5,7,9):
            X=s['x'+str(k)];I=s['I'+str(k)]
            assert np.max(abs(X[:,25:]-h[I].reshape(-1,18)))<1.e-10
            target=identity(z,g,k)[0]
            Z,G0=unpack(X)
            P=(1.-G0[:,k//2])*Z[:,k,None]*.01
            Q=(G0[:,1+k//2]-1)*Z[:,1+k,None]*.01
            assert np.max(abs(P+Q-Z[:,12+k,None]*P*Q-target))<1.e-9
            baseline=card(z[None],k)[0,1]
            largest=max(largest,float(np.max(abs(card(X,k)[:,1]-baseline))))
            count+=len(I)
        assert largest<1.e-9
        print(label,count,largest)
    merged=np.load('models/q4superA.npz')
    meta=read('runs/q4superA.json')
    x=ref['x']
    for name,doc in meta['blocks'].items():
        X=merged['x'+name];I=merged['I'+name]
        assert len(I)==doc['kept']
        assert np.max(abs(X[:,25:]-h[I].reshape(len(I),18)))<1.e-10
        gaps=list(map(int,doc['gaps']))
        A=mat(X,gaps[0]);B=mat(x[None],gaps[0])
        for prev,k in zip(gaps,gaps[1:]):
            L=link(x,prev,k)
            A=mat(X,k)@L@A
            B=mat(x[None],k)@L@B
        assert np.max(abs(A[:,1]-B[:,1]))<1.e-9
    print('joint',sum(d['kept']for d in meta['blocks'].values()))
    p=read('runs/q4prices.json')
    assert p['table'][0]['ids']==desc(ref['i'])
    assert all(e['after']>=p['table'][0]['after'] for e in p['table'])
    print('tight',p['screened'],p['reoptimized'],p['table'][0]['after'],p['table'][1]['after'])
    print('all numerical checks passed')
if __name__=='__main__':main()
