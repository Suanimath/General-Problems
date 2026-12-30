"""Front-plane / first-vertex spherical stop sign certificate.
Independent strict rational constants; no fixed bound on the air gap,
first thickness or surface powers. Only the first chief uses a real ray.
"""
from d5_balance import *
def run(tag='d5_frontsign'):
    theta3()
    old=json.load(open('runs/d4PupilFull_constants.json'))
    data=np.asarray(G[unique],'<f8')
    assert old['data_sha256']==hashlib.sha256(data.tobytes()).hexdigest()
    assert old['passed'] and (old['X']['value'],old['t2_max_mm']['value'],old['D_min_mm']['value'])==(250.,20000.,11.)
    assert old['wrong_bound']['value']<.040403 and not old['endpoint_ties']
    T=Q(20000);X=Q(21);E=Q('.100000001')
    aa=Q('.05233');cc=Q('.99862')
    assert (X-1)*aa>1
    rows={int(i):tuple(map(Q,G[i]))for i in unique}
    check={}
    def keep(name,v,j):
        if name not in check or check[name][0]>v:check[name]=(v,j)
    for j,(F,n,C)in rows.items():
        a,b,dk=F-1,C-1,(F-C)/(F*C)
        beta=(F-C)/b
        assert F>n>C>1 and F-1<Q('1.203')and n>Q('1.425')
        assert X*dk<1 and beta*(1+X*dk)<1
        h=(1/a+1/b+4/(a+b))/dk-X*(1/b-1/a)
        keep('H',h,j);keep('minus_beta',-beta,j)
        keep('Kfactor',a/b*(1-E/11),j)
        # L_k < 0 for either order, including w_F*w_C<0.
        R=a/b*(1+E/11)
        keep('L_margin',11-E*a/(F-C)-T*(R-1)**2/(4*R*F*C),j)
        for D in (11,60):
            bet,J=bcost((F,n,C),Q(D),T);assert beta==bet
            keep('J'+str(D),J,j)
    beta=Q('.06171');H=Q(237)
    assert -check['minus_beta'][0]<beta and check['H'][0]>H
    assert check['Kfactor'][0]>1 and check['L_margin'][0]>0
    R0=Q('6.2499') # conservative on-axis height at S1
    assert Q('6.25')*Q('.999999')>R0
    def barrier(J):return 4*J*R0*H*(1-beta)/(T*beta**2)
    J1=Q('.06245');J2=Q('.693')
    assert check['J11'][0]>J1 and check['J60'][0]>J2
    low=Q('4.5');nn=Q('1.425')
    assert barrier(J1)>low
    Y=H*(1-beta)/beta
    p=aa*(cc*(1-1/nn)*(1-1/low)-1/(nn*low))
    # For the positive-c2 alternative phi = angle in glass + eta,
    # using cos(eta)>0. The same inequality works for both signs.
    D1=(Y*p-2)*R0/Q('1.203')
    assert p>0 and D1-E>60 and barrier(J2)>X
    out=dict(count=len(rows),input_hash=old['data_sha256'],catalog_extrema={k:save(v)for k,v in check.items()},
        necessary_X_min_11=float(barrier(J1)),Y_min=float(Y),p_gap_over_X=float(p),D_F_min=float(D1),
        necessary_X_min_60=float(barrier(J2)),X_max=float(X),legacy_reverse=old['wrong_bound']['value'])
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
    print({k:v for k,v in out.items()if k not in ('catalog_extrema','input_hash')})
if __name__=='__main__':run(*sys.argv[1:])
