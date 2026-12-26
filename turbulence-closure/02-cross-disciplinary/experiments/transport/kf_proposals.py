"""Common roster for both KF256 windows. No access to inputs or trajectories."""
from dataclasses import asdict,replace
import sys
from contract import HERE,Entrant,Model,Trial
sys.path.insert(0,str(HERE.parent/"edge"))
from contour import gain

# Selected using validation track 0; see SCREEN.md and FIXED.md.
MAIN="strip"
K=160
S=.145
HEAD=.088
P=4
TILT=False
SCALE=1.25


def roster(c):
    if c.name not in ("extended","whole"):
        raise ValueError("unexpected source")
    jobs=[]
    def control(tag,m=None,k=48,family="cn",**kw):
        r=Trial(tag,m or tag,k,family,**kw)
        jobs.append(Entrant(tag,"kf",baseline=r))

    for m in ("ngm6","jh","ngm4","visible","band","fast","smag","dynamic","sdmm2",
              "ngmr","leith"):
        control(m)
    for m in ("jh","ngm6"):
        control(m+"_guard",m,48,"guard")
        control(m+"_head",m,40,pulse=6)
        control(m+"_safe",m,64)
    for a in (1.35,1.63):
        control(f"jh{round(100*a)}_head","jh",40,jh_gain=gain(a),pulse=6)
    control("jh_twin","jh",36,pulse=6)
    control("jh135_twin","jh",36,jh_gain=gain(1.35),pulse=6)
    control("budget","fast",36,pulse=6,tail=.75)
    control("strong_tail","fast",64,pulse=6,tail=.75)
    control("edge","balance",36,pulse=6,edge=True,tail=1.)
    control("two","balance",160,"sweep",edge=True,tail=1.)
    control("wave","fast",240,"wave")
    control("wave_jh","jh",240,"wave")
    control("wave_ngm6","ngm6",240,"wave")

    def add(tag,m,k=K,pulse=HEAD,**kw):
        opt=dict(cap=S,scheme="wide4")
        if m in ("joint","ring","line"):
            opt.update(angular=TILT,rate=SCALE if m in ("ring","line") else 1.)
        if m in ("ring","line"):
            opt.update(every=P,folded=m=="line")
        opt.update(kw)
        p=Model(m,k,**opt)
        e=replace(p,k=2*p.k,cap=pulse) if pulse is not None else None
        jobs.append(Entrant(tag,"kf",p,e))

    add("strip","line")
    add("strip_full_fft","line",folded=False)
    add("strip_free","line",guard=False)
    add("strip_angle","line",angular=not TILT)
    add("strip_fitted","line",rate=1.)
    add("strip_fixed","line",pulse=None)
    add("strip_old","line",scheme="if4")
    add("strip_dense","line",every=1)
    add("outer","ring")
    add("outer_free","ring",guard=False)
    add("drift","joint")
    add("drift_free","joint",guard=False)
    add("drift_angle","joint",angular=not TILT)
    add("drift_high","joint",rate=SCALE)
    add("flux","flux")
    add("clock_edge","edge")
    add("clock_visible","visible")
    add("clock_ngm6","ngm6")
    add("clock_jh","jh")
    add("clock_jh135","jh",A=1.35)
    add("clock_jh163","jh",A=1.63)
    return dict(jobs=[asdict(t) for t in jobs],primary=MAIN,
          comparators=[t for t in ("ngm6","jh","band","fast","ngmr","jh_head",
                "jh135_head","jh163_head","budget","two","wave","wave_jh","edge",
                "clock_ngm6","clock_jh","clock_jh135","clock_jh163","drift","strip",
                "outer") if t!=MAIN],
          detail=["strip","strip_dense","drift","outer","flux"])
