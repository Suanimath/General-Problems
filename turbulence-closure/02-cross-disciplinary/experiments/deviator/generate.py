"""Fuse the stress contraction into both steppers. Original sources remain frozen."""
from pathlib import Path
import numpy as np
from factor import variable

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"transport"
OPS=HERE.parent/"climate"/"cuda"/"operators.cu"


def one(source,old,new):
    if source.count(old)!=1:
        raise ValueError("incompatible source: "+old)
    return source.replace(old,new)


def fuse(source,n,cells=2.,spin=False):
    """Expand the changed functions in memory for NVRTC, never patch the originals."""
    code=(f"constexpr int NGRID={n};\nconstexpr double SCALE={variable(n,3,cells):.17g};\n"
          +(HERE/("spin.cu" if spin else "project.cu")).read_text())
    marker="__device__ inline Z crop("
    source=one(source,marker,code+"\n"+marker)
    source=one(source,"times(spectrum[b*P+off],1./R)",
                "times(assemble(code,j,b,P,off,spectrum),1./R)")
    source=one(source,"for(int k=0;k<4;++k) out[(F*b+k)*P+p]","for(int k=0;k<2;++k) out[(F*b+k)*P+p]")
    source=one(source,"for(int k=0;k<4;++k)out[(b*4+k)*P+p]","for(int k=0;k<2;++k)out[(b*2+k)*P+p]")
    return source


def degree(model):
    if model not in ("visible","bare","ngm4","ngm6","jh","fast","stage","line","ring",
                     "leith","balance","exponential"):
        raise ValueError("unsupported stress or tensor closure")
    return {"ngm4":2,"ngm6":3}.get(model,0)


def units(model,spin):
    d=degree(model)
    return {0:4,2:8,3:10}[d] if spin else 4+3*d


def price(p,n,frames,spin=False):
    """3N/2 units per trajectory for Model objects, with start-up stages included."""
    degree(p.base())
    total=p.fft_count(n,frames)
    t=p.k*frames
    calls=4*t if p.scheme=="rk4" else t+3*min(t,3)
    old={"ngm4":15,"ngm6":19}.get(p.method,5)
    ratio=(25./24.)**2*np.log(25.*n/16)/np.log(1.5*n) if p.method=="ring" else 1.
    return float(total-(old-units(p.base(),spin))*calls*ratio)


def classic_price(model,n,spin=False):
    """A complete five-stage step including the gate transforms, if any."""
    cost=5*units(model,spin)
    if model in ("fast","line","stage","ring"):
        # 'ring' in Batch also refreshes only on stage zero.
        cost+=20 if model=="stage" else 4
        if model!="line":
            cost*=(25./24.)**2*np.log(25.*n/16)/np.log(1.5*n)
    return float(cost)
