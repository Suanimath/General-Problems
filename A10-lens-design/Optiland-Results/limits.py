"""Profiling a common axial sensor shift, and a weak FFT finite-support bound."""
from pathlib import Path
import ctypes
import json
import math
import subprocess
import sys
import tempfile

import numpy as np
from assemble import SOURCES
from verify import compare, LINES

HERE = Path(__file__).resolve().parent
CHECKER = HERE.parent / SOURCES['rms'] / 'physical_check.cpp'


def fft_bandlimit(n=256, frequency=20.):
    # On any pupil line, a positive integer displacement k partitions samples
    # into chains of length at most ceil(n/k). The longest chain gives the
    # largest Rayleigh quotient of the symmetric shift (the path graph).
    def ceiling(k):
        if k == 0: return 1.
        if k >= n: return 0.
        return math.cos(math.pi/(math.ceil(n/k)+1))
    records=[]
    for wl in LINES:
        t = (n-1)*frequency*wl*1.e-3/2.
        k = math.floor(t)
        ceiling_interp=(1-t+k)*ceiling(k)+(t-k)*ceiling(k+1)
        records.append(dict(wavelength_um=wl,min_lag=t,ceiling=ceiling_interp))
    bound=(1.-sum(x['ceiling'] for x in records)/len(records))**2
    return dict(n=n,lp_per_mm=frequency,spectral=records,weak_loss_lower_bound=bound)


def compile_trace(tmp):
    name = str(Path(tmp)/'shoot.so')
    subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(CHECKER),'-o',name], check=True)
    fun=ctypes.CDLL(name).shoot
    fun.restype=ctypes.c_int
    fun.argtypes=[ctypes.c_int]*3+[ctypes.c_double]*2+[ctypes.c_void_p]*3
    return fun


def analyze(fun, challenge, key, n, m):
    base=HERE.parent/SOURCES[challenge]/'models'
    raw=(base/(key+'.report.json')).read_bytes()
    value,_,digest=compare(challenge,(base/(key+'.optiland.json')).read_bytes(),raw)
    d=json.loads(raw)
    g=d['geometry']
    p=d['prescription']
    s=np.array([[1./u['radius_mm'] if u['radius_mm'] else 0., u['thickness_after_mm'],1.,1.,1.,
                 u['clear_radius_mm']] for u in p['surfaces']],dtype=float)
    for e in g['elements']:
        s[e['front_surface'],2:5]=e['refractive_indices_FdC']
    stop=p['stop_surface']
    ap=p['stop_radius_mm']
    a,w=np.polynomial.legendre.leggauss(n)
    radial=np.sqrt((a+1.)*.5)
    # Rotate the denser quadrature to avoid sharing azimuths.
    theta=(np.arange(m)+(.351 if n==32 else 0.))*2.*np.pi/m
    pupil=np.ascontiguousarray(np.stack([np.outer(radial,np.cos(theta)),np.outer(radial,np.sin(theta))],axis=2).reshape(-1,2))
    weights=np.tile(np.repeat(w/(6*m),m),3)
    assert abs(weights.sum()-1.) < 1.e-14
    den={'rms':25.,'doublet':20.}[challenge]
    rows=[]
    def centered(v):
        return (v-weights@v)*np.sqrt(weights[:,None])/den
    for metric in d['field_metrics']:
        field=metric['field_deg']
        def trace(shift):
            t=s.copy()
            t[-1,1]+=shift
            dest=np.empty((3,n*m,4))
            code=fun(len(t),stop,n*m,np.deg2rad(field),ap,t.ctypes.data,pupil.ctypes.data,dest.ctypes.data)
            if code or dest[:,:,2].min()<-1.e-8 or dest[:,:,3].max()>1.e-8:
                raise ArithmeticError((key,'independent trace',field,code))
            return dest.reshape(-1,4)[:,:2]*1000.
        image=trace(0.)
        r=centered(image)
        # Each emergent ray is a line. A 10 um probe changes no ray before
        # the final air space. Both signs should give the same direction.
        b=centered((trace(.010)-trace(-.010))/20.)
        c0=float(np.sum(r*r))
        c1=float(np.sum(r*b))
        c2=float(np.sum(b*b))
        assert c2>0
        check=centered(trace(.0007))
        error=float(np.max(abs(check-r-.7*b)))
        assert error<1.e-10
        rows.append(dict(field_deg=field,c0=c0,c1=c1,c2=c2,
                         unconstrained_focus_um=-c1/c2,closure=error))
    c0,c1,c2=[float(np.mean([r[k] for r in rows]))for k in ('c0','c1','c2')]
    delta=-c1/c2
    gain=c1*c1/c2
    unconstrained=sum(r['c1']**2/r['c2'] for r in rows)/len(rows)
    assert abs(c0-value)<1.e-10
    assert 0 <= gain <= unconstrained+1.e-16
    return dict(challenge=challenge,key=key,sha256=digest,n=n,m=m,locked_score=value,trace_score=c0,
                linear_half=c1,quadratic=c2,common_shift_um=delta,
                score_gain_before_constraints=gain,independent_field_gain_illegal=unconstrained,
                fields=rows)


if __name__ == '__main__':
    if len(sys.argv) not in (1, 4):
        raise SystemExit('supply RMS and doublet model names and a result file stem')
    rms,dbl,stem = sys.argv[1:] or ('fixed20','plane','limits')
    if not all(s.replace('_','').isalnum() for s in (rms,dbl,stem)):
        raise SystemExit('unrecognized model or output file name')
    with tempfile.TemporaryDirectory() as t:
        fun=compile_trace(t)
        cases=[]
        for c,k in [('rms',rms),('doublet',dbl)]:
            for n,m in ((16,64),(32,128)):
                q=analyze(fun,c,k,n,m)
                cases.append(q)
                print(k,n,'shift in nm',1000*q['common_shift_um'],'unconstrained M gain',q['score_gain_before_constraints'],'illegal split',q['independent_field_gain_illegal'])
    fft=fft_bandlimit()
    print('weak all-pupil support lower bound',fft['weak_loss_lower_bound'])
    (HERE/'runs'/(stem+'.json')).write_text(json.dumps(dict(refocus=cases,fft=fft),indent=2,allow_nan=False)+'\n')

