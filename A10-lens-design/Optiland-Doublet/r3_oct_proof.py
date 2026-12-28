"""An exact lower bound outside the previously certified eight-dimensional
box. The degrees >=3 are bounded by weighted AM-GM. For f<=101 the linear
term has a sign. An ellipsoid, including all signs of the shape gradient,
is compared directly to the original chart in rational arithmetic.
"""
from r3_oct import *
from r3_stationary import exact
from functools import lru_cache


def dot(a,b):return sum((x*y for x,y in zip(a,b)),Q(0))
def form(u,A,v):return dot(u,[dot(r,v)for r in A])


def positive(M):
    S=[r.copy() for r in M];p=[]
    assert all(S[j][i]==S[i][j] for i in range(8) for j in range(8))
    for i in range(8):
        d=S[i][i]
        if d<=0:return []
        p.append(d)
        for j in range(i+1,8):
            for k in range(i+1,8):
                S[j][k]-=S[i][k]*S[j][i]/d
    return p


def proof_inputs(tag):
    raw=Path('runs/'+tag+'.json').read_bytes();d=json.loads(raw)
    s=read('runs/r2_certexact.json')
    c=read('runs/r3focus_cert.json')
    l,g,B,ang,nodes=source_data()
    src,labels=source8(d['degree'])
    assert sha256(src.encode()).hexdigest()==d['sha256']
    assert d['input_lens']==l.tolist() and d['glass']==g.tolist()
    assert d['key']=='r3focus' and d['rays']==len(nodes)*9==9216 and d['fixed_f_center']==101.
    assert d['exponents']==list(map(list,labels)) and len(labels)==len(d['bounds'])
    assert d['extent'][0]>0 and d['extent'][-1]>0 and len(set(d['extent'][:7]))==1
    assert d['frame'][-1]==[0]*7+[1] and d['tail']>=0 and d['degree']>=2
    assert c['reference']==s['at']=='r2edge' and c['candidate']==d['key']
    young=exact(report('r3focus'));old=exact(report(s['at']))
    shift=rational_solve(B,[(a-b)for a,b in zip(young[:7]+[Q(101)],old)])
    assert 0<shift[-1]<Q(s['delta_efl_mm']) and B.tolist()==s['frame']
    col=[rational_solve(B,u)for u in zip(*d['frame'])]
    for i in range(7):
        assert col[i]==[Q(j==i)for j in range(8)]
    assert col[7][-1]==1
    rad=[Q(s['radius'])]*7+[Q(s['delta_efl_mm'])]
    assert all(abs(v)<r for v,r in zip(shift,rad))
    T={tuple(e):bounds(b)for e,b in zip(labels,d['bounds'])if sum(e)>0}
    return T,d,c,shift,rad,list(map(list,zip(*col))),sha256(raw).hexdigest(),young


def lower(T,d,alphas):
    D=[[Q(0)for j in range(8)]for i in range(8)]
    E=[Q(0)]*8
    loss=[Q(0)]*8
    for p,(l,h) in T.items():
        n=sum(p);u=alphas[0]**(n-p[7])*alphas[-1]**p[7]
        l,h=l*u,h*u
        if n==1:
            j=p.index(1)
            if j==7:
                assert h<0
                D[7][7]-=h # -t7 >= t7^2 on the physical half-cube
            else:E[j]=max(-l,h)
        elif n==2:
            if 2 in p:
                j=p.index(2);D[j][j]+=l
            else:
                i,j=[a for a,v in enumerate(p)if v]
                D[i][j]=D[j][i]=(l+h)/4
                loss[i]+=(h-l)/4;loss[j]+=(h-l)/4
        else:
            if any(a%2 for a in p[:7]):harm=max(-l,h)
            else:harm=max(Q(0),h if p[7]%2 else -l)
            if harm:
                for i,v in enumerate(p):
                    if v:loss[i]+=harm*v/n
    for j in range(8):
        loss[j]+=Q(d['tail'])*alphas[j]**(d['degree']+1)
        D[j][j]-=loss[j]
    return D,E,loss


def bound(args,a,b,show=False):
    T,d,c,q,rad,H,fingerprint,young=args
    alpha=[a]*7+[b];assert all(Q(0)<u<=Q(1)for u in alpha)
    w=[Q(v)*t for v,t in zip(d['extent'],alpha)]
    M,E,loss=lower(T,d,alpha)
    piv=positive(M)
    if not piv:return None
    eye=[[Q(j==i)for j in range(8)]for i in range(8)]
    inv=[rational_solve(M,u) for u in eye]
    assert all([dot(t,u)for t in M]==e for e,u in zip(eye,inv))
    # If score(t)<=score(0), t'Mt <= sum E_i |t_i|. Apply Cauchy
    # in M, then again to bound projections onto each old coordinate.
    R2=form(E,[[abs(x)for x in row]for row in inv],E)
    U=[[x*y for x,y in zip(row,w)]for row in H]
    sq=[form(l,inv,l)*R2 for l in U]
    if any(v>=(r-abs(x))**2 for v,r,x in zip(sq,rad,q)):return None
    assert Q(c['stationary_shape_ball_radius'])<min(w[:7])
    assert 0<101-young[7]<w[7]
    assert all(abs(row[-1]*(101-young[7]))<w[i]for i,row in enumerate(H[:7]))
    half=[sum(abs(Q(z))*u for z,u in zip(row,w)) for row in d['frame']]
    if show:
        print(d['tag'],'alpha',float(a),float(b),'half',[hi(x)for x in half])
        print('LDL',list(map(lo,piv)),'inner',np.sqrt([hi(x)for x in sq]))
    return dict(origin=d['tag'],file_sha256=fingerprint,key=d['key'],active_efl_mm=101.,
             input_chart='runs/r2_certexact.json',stationary='runs/r3focus_cert.json',
             alpha=[str(a),str(b)],half_widths_lower=list(map(lo,w)),enclosing_radii=list(map(hi,half)),
             coordinate_order=['c0','c1','c2','t','gap','u','defocus','EFL'],
             interval_gradient_errors=list(map(hi,E)),diagonal_losses=list(map(hi,loss)),
             ldl_pivots_lower=list(map(lo,piv)),ellipsoid_radius2_upper=hi(R2),
             inner_displacement2_upper=list(map(hi,sq)),
             translation_abs_upper=[hi(abs(z))for z in q],old_half_widths_lower=list(map(lo,rad)),
             upper_remaining_gain=c['upper_remaining_gain'],optimum_score_interval=c['optimum_score_interval'])


def verify(tag='r3oct3',scale=0,fscale=0):
    args=proof_inputs(tag)
    if scale:a=Q(scale);b=Q(fscale or scale)
    else:
        # Select a convenient subcube. The reported test is independent
        # of the monotonicity of the numerical choice of scale.
        i=0;j=1001
        while j>i+1:
            k=(i+j)//2;v=Q(k,1000)
            if bound(args,v,v):i=k
            else:j=k
        assert i>0
        a=b=Q(i,1000)
    doc=bound(args,a,b,True)
    assert doc is not None
    Path('runs/'+tag+'_proof.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':verify(*sys.argv[1:])

