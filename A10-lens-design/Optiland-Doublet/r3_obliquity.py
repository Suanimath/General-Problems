"""Post-hoc entry-glass obstruction test on a held-out failed condition.

Unit directions, explicit Snell vector at face one, impact parameter about
the centre of face two. Also compute the discriminants from the ray at the
second vertex plane. This checks only the selected fixed prescriptions.
"""
from r3_spectraloptics import table
from r3_gapwindow import reference
from base import load,G,names
from r3_balance import plan,refs,path,get,put,h
import numpy as np,sys

def dot(a,b):return np.sum(a*b,axis=-1)

def inspect(start,spectrum,tables,real):
    """The infeasible nodes fail before propagation into the air space."""
    z=np.asarray(start,dtype=real);t=10*z[3];c=z[0]/100;C=z[1]/100
    assert c>0 and C>0 and t>0
    raw=tables.astype(real)
    x=real('6.25')*raw[:,:2]
    u=np.zeros((len(raw),3),dtype=real)
    angle=(np.arccos(real(-1))/120)*raw[:,2]
    u[:,1]=np.sin(angle);u[:,2]=np.cos(angle)
    normal=np.array([0,0,1],dtype=real)
    p=np.column_stack((x,np.zeros(len(raw),dtype=real)))
    n=np.asarray(spectrum,dtype=real)[raw[:,3].astype(int)]
    # Solve the first intersection with the vertex branch and refract.
    l=u[:,2]-c*dot(p,u)
    rad=dot(p,p)
    g2=l*l-c*c*rad
    assert np.all(g2>0) and np.all(l>0)
    s=c*rad/(l+np.sqrt(g2))
    first=p+s[:,None]*u
    N=normal-c*first
    assert np.max(abs(dot(N,N)-1))<2.e-14
    q=dot(N,u)
    K=(n*n-1)/(np.sqrt(q*q+n*n-1)+q)
    v=u+K[:,None]*N
    assert np.all(v[:,2]>0)and np.max(abs(dot(v,v)-n*n))<2.e-14
    # v is optical momentum n*d. The dimensionless squared product at
    # the air interface is n^2 * sin^2(theta_i), or >n^2 for a missed sphere.
    a=C*np.cross(v,normal);b=np.cross(v,normal-C*first)
    A=dot(a,a);B=dot(a,b);D=dot(b,b)-1
    test=dot(a*t+b,a*t+b)
    # Separate computation in the local coordinate system of face 2.
    plane=first+((t-first[:,2])/v[:,2])[:,None]*v
    plane[:,2]=0
    m=v[:,2]-C*dot(plane,v)
    disc=m*m-C*C*n*n*dot(plane,plane)
    discrepancy=np.max(abs((n*n-disc)-test)/(1+test))
    assert discrepancy<2.e-13
    delta=B*B-A*D
    assert np.all(A>=0)
    active=A>0
    empty=(active&(delta<0))|(~active&(D>0))
    ok=active&(delta>=0)
    lo=np.full_like(A,-np.inf);hi=np.full_like(A,np.inf)
    assert np.any(ok)
    lo[ok]=(-B[ok]-np.sqrt(delta[ok]))/A[ok]
    hi[ok]=(-B[ok]+np.sqrt(delta[ok]))/A[ok]
    j=int(hi.argmin());k=int(test.argmax())
    closest=np.full_like(A,2.)
    closest[active]=np.maximum(2.,-B[active]/A[active])
    envelope=dot(a*closest[:,None]+b,a*closest[:,None]+b)
    decisive=int(np.argmax(envelope))
    absent=test>n*n;tir=(test>1)&~absent
    assert np.all((test<=1)==((t>=lo)&(t<=hi)&~empty))
    def ray(i):
        return dict(px=float(raw[i,0]),py=float(raw[i,1]),field_deg=1.5*float(raw[i,2]),
          wave='FdC'[int(raw[i,3])],n2=float(n[i]**2),product=float(test[i]),
          discriminant=float(disc[i]),margin_to_air=float(1-test[i]),upper_mm=float(hi[i])if ok[i]else None,
          min_t_at_least_2=float(envelope[i]),minimizing_t=float(closest[i]))
    return dict(nodes=len(x),absent=int(absent.sum()),tir=int(tir.sum()),t_mm=float(t),
        start_lower_mm=float(max(lo)),upper_mm=float(hi[j]),tight=ray(j),maximum=ray(k),
        stationary=int((~active).sum()),empty=int(empty.sum()),feasible=bool(not empty.any() and max(lo)<=min(hi)),
        no_interval=ray(int(np.flatnonzero(empty)[0]))if empty.any()else None,
        worst_minimum=ray(decisive),possible_above_2=bool(not empty.any() and max(2,max(lo))<=min(hi)),
        first_margin=float(np.min(g2)),max_relative_error=float(discrepancy))

def run(label='r3balance',tag='r3obliquity'):
    doc=plan(label);audit=get(label+'_trace')
    assert audit['plan']==h(path(label+'_plan'))
    pair=load('r3limit')[1];material=G[pair[0]]
    idx,=np.flatnonzero((reference()==pair).all(axis=1))
    marker=audit['summary'][5]['misses']
    assert len(marker)==1 and marker==audit['summary'][4]['misses']
    target=marker[0];row,=[v for v in doc['rows']if v['key']==target]
    refs(label,row)
    grids=table('C3','r3twelve')
    small=np.concatenate([np.column_stack((t[:,[0,1,3]],np.full(len(t),i)))for i,t in enumerate(grids)])
    raw=np.load('runs/r3_pupil.npz')['nodes'][:,:2]
    full=np.concatenate([np.column_stack((raw,np.full(len(raw),j),np.full(len(raw),i)))for i in range(3)for j in range(3)])
    assert len(small)==12 and len(full)==9216
    rows=[];witness={}
    for m in (4,5):
        name=label+str(m)+'_'+target
        with np.load(path(name).with_suffix('.npz'))as data:
            ids=np.flatnonzero(data['index']==idx)
            assert len(ids)>0 and np.all(data['loss0'][ids]==1.e21)
            for j in ids:
                z=data['value'][j,:9];layer=int(data['number'][j])
                identity=z.tobytes()
                if identity in witness:
                    v=rows[witness[identity]]
                    assert v['layer']==layer
                    v['methods'].append(m)
                    continue
                entry=dict(methods=[m],layer=layer,z=z.tolist())
                for k,x in [('cheap',small),('pupil',full)]:
                    a,b=[inspect(z,material,x,r)for r in (np.float64,np.longdouble)]
                    assert all(a[u]==b[u]for u in ('nodes','absent','tir','possible_above_2','empty'))
                    assert abs(a['upper_mm']-b['upper_mm'])<1.e-7
                    assert abs(a['maximum']['product']-b['maximum']['product'])<1.e-9
                    assert abs(a['worst_minimum']['min_t_at_least_2']-b['worst_minimum']['min_t_at_least_2'])<1.e-9
                    entry[k]=b
                witness[identity]=len(rows);rows.append(entry)
    control=inspect(load('r3limit')[0],material,full,np.longdouble)
    assert control['tir']==control['absent']==0 and control['possible_above_2']
    assert all(r['cheap']['tir']+r['cheap']['absent']>0 and r['pupil']['maximum']['product']>1 for r in rows)
    assert all(r['methods']==[4,5]for r in rows)
    record=dict(plan=audit['plan'],key=target,seed=row['seed'],pair=[names[i]for i in pair],rows=rows,control=control)
    put(tag,record)
    for r in rows:
        print(r['methods'],r['layer'],r['cheap']['t_mm'],[(u['absent'],u['tir'],u['upper_mm'],u['maximum']['product'])for u in (r['cheap'],r['pupil'])])

if __name__=='__main__':run(*sys.argv[1:])
