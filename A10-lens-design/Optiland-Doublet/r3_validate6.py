"""Verify the index, surface signatures, two chromatic moments and
fourth-order optical path of every retained sextic seed on the CPU.
"""
from r3_compare import *
from r2_wave import terms


def check(tag):
    d=json.loads(Path('runs/'+tag+'.json').read_text())
    v=np.load('models/'+tag+'_seeds.npz')
    z,i,s,t=[v[k]for k in ('z','i','s','rows')]
    assert len(z)==d['kept'] and np.array_equal(z,t[:,:9])and np.array_equal(i,t[:,21:23])
    assert np.all(np.isfinite(t)) and np.all((s==0)|(s==10)) and np.array_equal(s,t[:,20])
    N=G[i,1];q=V[i[:,0]]/V[i[:,1]]
    rev=q>1.
    counters=[]
    for order in d['orders']:
        side=bool(order['reversed'])
        p=allpairs()[::d['stride'],::(-1 if side else 1)].astype(np.int32,order='C')
        assert len(p)==order['pairs'] and sha256(p.tobytes()).hexdigest()==order['sha256']
        code=lambda x:x[:,0]*len(G)+x[:,1]
        assert np.all(np.isin(code(i[rev==side]),code(p)))
        counts=np.zeros(22,dtype=int)
        for j in order['passes']:
            assert sum(j['counts'])==6*len(p)
            sel=(rev==side)&(t[:,25]==j['seed']-d['seed']-10000*int(side))
            assert sel.sum()==j['retained']
            if sel.any():assert min(t[sel,9])==j['minimum']
            counts+=j['counts']
        counters.append(dict(reversed=side,polynomials=counts.sum().item()//6,roots=int(sum(counts[1:])),
           through_profile=int(sum(counts[6:])),accepted_by_sign=counts[6:].tolist(),retained=int((rev==side).sum())))
    f=100.+z[:,8];n,m=N.T
    c0,c1,c2=z[:,:3].T*f/100.
    ht,gap,ut=z[:,3:6].T*10./f
    E=ht/n;F=ut/m
    x=(1.-n)*c0
    a=1.+E*x;y=x+a*c1*(n-1.)
    b=a+gap*y;w=y-b*c2*(m-1.);A=b+F*w
    c3=(w+1.)/((1.-m)*A)
    sign=(x>0.).astype(int)+2*(y>x/n**2)+4*(w>m*m*y)+8*(w<-m*m)
    # Near exact collimation a recovered velocity may have a tiny
    # sign of either direction. Compare actual values in such cases.
    distance=np.min(abs(np.stack((x,y-x/n**2,w/m**2-y,1.+w/m**2))),axis=0)
    assert np.all((t[:,23]==sign)|(distance<1.e-11))
    assert np.all((y>0.)!=rev)
    assert np.all((((m-1.)*(c2-c3+(m-1.)*F*c2*c3))<0.)==rev)
    velocity_norm=np.max(abs(t[:,13:16]-np.stack((x,y,w),axis=1)))
    W=A+(b-A)**2/ut
    Z=(1.-a)**2/ht-a*y+q*(W+b*y)
    B=(b*E*Z+b*(a-1.)/n+q*(gap*(W+b*y)+a*(ut+A-b)/m))/(a*b)
    residual=np.column_stack((Z-t[:,16],B-t[:,18]))
    assert np.max(abs(residual))<3.e-6 and velocity_norm<1.e-9
    max_surface=np.zeros(2);recheck=[]
    for j in range(len(z)):
        wv=terms(z[j],i[j])[0]
        err=np.array([wv[0]*f[j]**3-t[j,17],wv[1]*f[j]**2-t[j,19]])
        max_surface=np.maximum(max_surface,abs(err))
        if j%97==0:
            r,_,info=measure(z[j],i[j],int(s[j]),12,0.)
            recheck.append([abs(r-t[j,10]),abs(info[10]-t[j,12])])
    assert np.max(max_surface)<3.e-6 and np.max(recheck)<1.e-5
    data=dict(counters=counters,retained=len(z),velocity_norm=velocity_norm,
          max_colour=np.max(abs(residual),axis=0).tolist(),max_cubic=max_surface.tolist(),
          spot_checks=len(recheck),max_ray_diff_um_fc_mm=np.max(recheck,axis=0).tolist())
    Path('runs/'+tag+'_check.json').write_text(json.dumps(data,indent=2)+'\n')
    print('verified',len(z),'target errors',data['max_colour'],max_surface)
    print(counters)


if __name__=='__main__':check(sys.argv[1])
