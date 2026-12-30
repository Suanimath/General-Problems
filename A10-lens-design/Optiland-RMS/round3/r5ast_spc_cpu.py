"""Single-core q4 spherical adjoint + inherited five-lens clearances and exact work counters."""

import ctypes as ct
import hashlib, subprocess, time
from pathlib import Path
from functools import lru_cache
import numpy as np
from q4_cpu import CPU
import q4_core as qc

names = (
    "calls",
    "grad",
    "prepare_failed",
    "primary",
    "extremum",
    "aiming_passes",
    "surfaces",
    "completed",
    "reverse_channels",
    "aim_retries",
    "rejected",
    "adjoint_rays",
)


def source():
    txt = Path("adjoint.cu").read_text()
    a = txt[
        txt.index('extern "C" __global__ void prepare') : txt.index('extern "C" __global__ void chain')
    ]
    a = a.replace('extern "C" __global__ void prepare(', "static inline void prepare(int j,double step,")
    a = a.replace("int j=blockIdx.x*blockDim.x+threadIdx.x;", "")
    a = a.replace("double", "long double").replace("2e-7", "step")
    a = txt[txt.index("struct V") : txt.index('extern "C" __global__ void prepare')] + a
    r = txt[txt.index("D double relative") : txt.index("// Shift and weight")]
    r = r.replace('extern "C" __global__ void rays(', "static inline void rays(int j,")
    r = r.replace("int j=blockIdx.x*blockDim.x+threadIdx.x;", "")
    raw = Path("q4_adj.cpp").read_text().replace("// PREPARE", a).replace("// RAYS", r)

    def sub(key, replace):
        nonlocal raw
        assert raw.count(key) == 1, key
        raw = raw.replace(key, replace)

    sub(
        "if(mode<6||!prepare0(x,mode,43,S,T,R,cfg))return 0;",
        "cost[0]++;cost[1]+=R>1;if(mode<6||!prepare0(x,mode,43,S,T,R,cfg)){cost[2]++;cost[10]++;return 0;}",
    )
    sub("Step steps[12];", "cost[3+(radii!=0)]++;Step steps[12];")
    sub(
        "V P=H.P,U=H.U,V0=i?steps[i-1].U:inc;",
        """V P=H.P,U=H.U,V0=i?steps[i-1].U:inc;
  if(i==monitor_i && monitor_buffer){
    V a=XY(q.x,q.y,U);
    V b=u+a*(s[i+12]/U.z);
    double *z=monitor_buffer+9*(g-monitor_raw);
    z[0]=P.x-U.x*P.z/U.z;z[1]=P.y-U.y*P.z/U.z;
    z[2]=U.x;z[3]=U.y;z[4]=U.z;
    z[5]=q.x;z[6]=q.y;z[7]=b.x-b.z*U.x/U.z;z[8]=b.y-b.z*U.y/U.z;
  }""",
    )
    sub("cost[0]++;cost[1]+=R>1;", "monitor_raw=raw;cost[0]++;cost[1]+=R>1;")
    sub("const int count=N*15,M=2*count+12;", "S[23]+=monitor_pull;const int count=N*15,M=2*count+12;")
    sub(
        "for(int attempt=0;attempt<=it;attempt++){",
        "for(int attempt=0;attempt<=it;attempt++){cost[5]++;",
    )
    sub("double h=q.x*q.x+q.y*q.y,bb=", "cost[6]++;double h=q.x*q.x+q.y*q.y,bb=")
    sub("if(retry)continue;", "if(retry){cost[9]++;continue;}cost[7]++;if(R>1)cost[11]++;")
    sub("if(R>1)back(", "if(R>1)cost[8]++;if(R>1)back(")
    assert raw.count("if(bad)return 0;") == 2
    raw = raw.replace("if(bad)return 0;", "if(bad){cost[10]++;return 0;}")
    return (
        "static long long cost[12]={}; static int monitor_i=-1; static double *monitor_raw=nullptr,*monitor_buffer=nullptr,monitor_pull=0.;\n"
        + raw
        + "\n"
        + Path("r5ast_spc.cpp").read_text()
    )


active_libraries = []


@lru_cache(2)
def library(size=6):
    code = source()
    if size == 7:
        from r5ast_spc7 import lift

        code = lift(code)
    h = hashlib.sha256(code.encode()).hexdigest()[:15]
    path = Path(f"runs/r5ast_spc_{h}.so")
    if not path.exists():
        tmp = path.with_suffix(".tmp.so")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-march=native",
                "-ffp-contract=fast",
                "-O3",
                "-fno-math-errno",
                "-fPIC",
                "-x",
                "c++",
                "-shared",
                "-o",
                str(tmp),
                "-",
            ],
            input=code,
            text=True,
            check=True,
        )
        tmp.replace(path)
    obj = ct.CDLL(str(path))
    i, p = ct.c_int, ct.c_void_p
    obj.q4raw.argtypes = [p, p, i, p, i, i, i, p, p, p, p, p]
    obj.q4final.argtypes = [p, p, i, i, p, p, p, p, p]
    obj.readwork.argtypes = [p]
    obj.inherited.argtypes = [i, i, i, p, p, p, p, p]
    obj.capture.argtypes = [i, p]
    obj.pull.argtypes = [ct.c_double]
    obj.price.argtypes = [i, p, p, i, p, i, p, p, ct.c_double]
    active_libraries.append(obj)
    return obj


def work():
    w = np.zeros(len(names), np.int64)
    library()
    for v in active_libraries:
        c = np.zeros_like(w)
        v.readwork(c.ctypes.data)
        w += c
    return dict(zip(names, w.tolist()))


def difference(y):
    return {k: v - y[k] for k, v in work().items()}


class Cut(Exception):
    pass


class Clock:
    """CPU budget includes failures. Enforce before and after every oracle, discard late candidates."""

    def __init__(self, budget):
        self.initial = work()
        self.budget = float(budget)
        self.t = time.process_time()
        self.wall = time.perf_counter()
        self.calls = 0

    def check(self):
        if time.process_time() - self.t >= self.budget:
            raise Cut()

    def used(self):
        return time.process_time() - self.t

    def report(self):
        return dict(
            counters=difference(self.initial),
            cpu_s=self.used(),
            wall_s=time.perf_counter() - self.wall,
            cap_s=self.budget,
        )


class Host(CPU):
    def __init__(self, slot, k):
        # Normalized q4 coordinates carry EFL, F-number and stop solves.
        d = dict(
            efl=49.500000001,
            fno=4.0799999999,
            slot=int(slot),
            gap=1e-9,
            reserve=1e-9,
            rim_scale=1.0,
            rim_extra=1e-8,
        )
        if k == 16:
            from f4_kkt import grid

            super().__init__(
                d,
                k,
                np.vstack(([[0.0, 0.0, 0.0]], grid(16, 64, True), [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])),
            )
        else:
            super().__init__(d, k)
        self.lib = library()
        self.inherit = np.empty((44, 31))

    def __call__(self, x, R=26, it=4, *, pair=None, clock=None):
        if clock:
            clock.check()
        res = super().__call__(x, R, it)
        if clock:
            clock.check()
        if res is None:
            return None
        if pair is None:
            return res
        a = self.out if R > 1 else self.raw
        assert 0 <= pair <= 10
        self.lib.inherited(
            pair, R, self.N, *(q.ctypes.data for q in (self.cfg, self.S, self.T, a, self.inherit))
        )
        return res[0], self.inherit[:R]


@lru_cache(10)
def host(slot, k, cols=43):
    if cols == 50:
        from r5ast_spc7 import SevenHost

        return SevenHost(slot, k)
    assert cols == 43
    return Host(slot, k)


def test():
    x, idx, d = qc.baseline("f4n1")
    init = work()
    for k in (4, 7, 13, 16):
        t = host(11, k)
        old = CPU(d, k, t.nodes)
        for R in (1, 26):
            a, b = old(x, R, 4)
            c, e = t(x, R, 4)
            assert np.array_equal(a, c) and np.array_equal(b, e)
            print("equal", k, R, t.N)
    print("counts", difference(init))
    rng = np.random.default_rng(41)
    s0 = []
    for j in range(11):
        m = host(11, 7)
        ref = x.copy()
        ref[12:23] += rng.normal(size=11) * 0.007
        D = rng.normal(size=25)
        h = 1.0e-6
        y, c = m(ref, 26, pair=j)
        g = D @ c[1:]

        def eval(z):
            q = ref.copy()
            q[:25] += z * D
            return m(q, 1, pair=j)[1][0].copy()

        a = (eval(h) - eval(-h)) / (2 * h)
        diff = float(abs(g - a).max())
        print("jac", j, diff)
        assert diff < 3.0e-6
        s0.append(diff)
    print("OK", work())


if __name__ == "__main__":
    test()
