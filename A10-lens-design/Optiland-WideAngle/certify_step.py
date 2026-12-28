"""Analytic descent and a Taylor bound on two physical one-parameter families.

The pupil and reference rays are obtained by the local FP64 eikonal.
The derivative bound is analytic for those fixed ray constants. This is not
a rounding enclosure for the separate contest software.
"""
from optical import beam, wl, para, pixels, path, save, load, get
from audit import fixed
from pathlib import Path
import hashlib, json, sys
import numpy as np


def calc(s, stop, ap, field, n, sensor_radius, fields=20.):
    # R(d) and R(d)^2 - |D(d)|^2 + (D(d).v)^2 are quadratic square roots.
    # At the origin compute the exact first slope. On the interval use a
    # uniform upper bound on the absolute value of the second derivative.
    def root(A,B,C):
        minimum = A - 2*abs(B)*sensor_radius - abs(C)*sensor_radius**2
        assert np.all(minimum > 0.)
        return B/np.sqrt(A), abs(A*C-B*B)/minimum**1.5
    _,_,xp=para(s,stop)
    pts,mask=pixels(n)
    pupil=np.vstack(([[0,0],[0,1],[0,-1],[1,0],[-1,0]],pts))
    traces=[beam(s,stop,ap,field,l,pupil) for l in range(3)]
    assert all(t[:,6].min()>0 and t[:,7].max()<1.e-8 for t in traces)
    X=[[] for _ in range(2)]
    for w,t in enumerate(traces):
        of=t[0,:2]
        v=t[:,2:4]
        inv=1/np.sqrt(1-np.sum(v*v,axis=1))
        z=v*inv[:,None]
        V=v[5:]
        D=t[5:,:2]-of
        U=z[5:]-z[0]
        off=of-traces[1][0,:2]
        dz=z[0]-traces[1][0,2:4]/np.sqrt(1.-np.sum(traces[1][0,2:4]**2))
        def dot(x,y):return np.sum(x*y,axis=-1)
        a=xp*xp+dot(of,of)
        b=-xp+of@z[0]
        c=1+z[0]@z[0]
        r0,r2=root(a,b,c)
        q0,q1=dot(D,V),dot(U,V)
        h0,h2=root(a-dot(D,D)+q0**2,b-dot(U,D)+q0*q1,c-dot(U,U)+q1**2)
        factor=2*np.pi/wl[w]
        phase=factor*path(t[5:],t[0],xp)
        slope=factor*(inv[5:]-inv[0]-q1+r0-h0)
        acc=factor*(r2+h2)
        amp=t[5:,5]
        power=amp**2
        assert np.all(power>0)
        attenuation=np.log(power)
        spread=float(np.ptp(attenuation))
        average=np.average(attenuation,weights=power)
        den=power.sum()
        ids=np.full(mask.shape,-1)
        ids[mask]=np.arange(mask.sum())
        for axis,du in enumerate([t[1,3]-t[2,3],t[3,2]-t[4,2]]):
            sign=-1 if du>0 else 1
            lag=(n-1)*fields*wl[w]/abs(du)
            k=int(lag)
            assert 0<k<n-1
            grid=ids if axis==0 else ids.T
            bands=np.zeros(7,dtype=complex)
            for j,weight in [(k,k+1-lag),(k+1,lag-k)]:
                left,right=grid[:-j],grid[j:]
                ij=(left>=0)&(right>=0)
                i,y=left[ij],right[ij]
                arg=sign*(phase[i]-phase[y])-2*np.pi*fields*off[1-axis]
                darg=sign*(slope[i]-slope[y])-2*np.pi*fields*dz[1-axis]
                d2max=acc[i]+acc[y]
                g=(attenuation[i]+attenuation[y])*.5-average
                r=amp[i]*amp[y]/den
                correl=r*np.exp(1j*arg)
                rate=np.abs(darg)+sensor_radius*d2max
                # |Z|<=1 by Cauchy-Schwarz at every scale. For uniform
                # scaling the derivative of the log denominator is a
                # weighted mean and its curvature a variance.
                l1=np.hypot(spread,float(np.max(abs(arg))))
                bands+=weight*np.array([correl.sum(),np.dot(correl,g+1j*arg),
                    np.dot(correl,1j*darg),l1,l1**2+spread**2/4,
                    np.dot(r,rate),np.dot(r,rate**2+d2max)])
            X[axis].append(bands)
    return np.mean(np.asarray(X),axis=1)


def certify(key,n=256,radius=1.e-4,emin=23.52002):
    p=Path('models')/key
    doc=json.loads(p.with_suffix('.report.json').read_text())
    s,stop,ap=fixed(doc)
    x=para(s,stop)[0]
    emin=min(emin,23.52+.2*(x-23.52))
    scale_limit=(x-emin)/x
    assert scale_limit>0 and doc['official'] and doc['eligible']
    X=np.vstack([calc(s,stop,ap,t,n,radius) for t in doc['settings']['fields_deg']])
    M=abs(X[:,0]);obj=np.mean((1.-M)**2)
    if n==256: assert abs(doc['score']-obj)<1.e-10
    result={'key':key,'sha256':hashlib.sha256(p.with_suffix('.optiland.json').read_bytes()).hexdigest(),
            'score':float(obj),'N':n,'EFL_mm':x}
    for j,(name,size) in enumerate([('scale',scale_limit),('sensor_mm',radius)]):
        slope=(np.conj(X[:,0])*X[:,j+1]).real/M
        D=-2*np.mean((1-M)*slope)
        L=X[:,3+2*j].real
        H=X[:,4+2*j].real
        limit=M-L*size
        assert np.min(limit)>.1
        bound=2*np.mean(L**2+(1-limit)*(H+L**2/limit))
        # The safety factor pads the analytic curvature estimate; the bound
        # does not address differences between independent ray tracers.
        bound*=1.00001
        step=-np.sign(D)*min(abs(D)/bound,size)
        ref=-D*step-.5*bound*step**2
        result[name]=dict(gradient=float(D),bound_second=float(bound),interval_radius=float(size),
            step=float(step),lower_gain=float(ref),mtf_derivatives=slope.tolist())
        print(key,n,name,'D',D,'L',bound,'step',step,'gain >=',ref,flush=True)
    Path('runs/'+key+'_descent_'+str(n)+'.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    for key in sys.argv[2:]:
        certify(key,int(sys.argv[1]))

