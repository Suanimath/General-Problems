"""Check snapshot-to-snapshot differences and Fourier support without integrating."""
from pathlib import Path
import numpy as np
from check_kf import frame, encode, decode, Q, X, Y, INV, MASK, nonlinear, save

def summary(root):
    result = []
    for t in (0,1,2,32,33,100,200,300,400,498,499):
        w = frame(root, t)
        a = encode(w)
        s = np.abs(a)**2
        s[:,1:-1] *= 2
        size = np.sqrt(s.sum())
        result.append(dict(frame=t, omega_rms=size, mean=a[0,0].real,
                           enstrophy=.5*s.sum(), energy=.5*(INV*s).sum(),
                           kx_p85_ky_pos=np.sqrt(s[85,1:].sum())/size,
                           kx_m85_ky_pos=np.sqrt(s[-85,1:].sum())/size,
                           ky_p85=np.sqrt(s[:,85].sum())/size,
                           outside_square=np.sqrt(s[np.maximum(abs(X),Y)>85].sum())/size,
                           outside_disk=np.sqrt(s[Q>85**2].sum())/size))
    return result


def differences(root):
    rows = []
    for t in (2,32,100,200,300,400,497):
        a,b,w,d,e = [frame(root, t+j) for j in (-2,-1,0,1,2)]
        z = encode(w)
        f = nonlinear(z)*MASK-(.001*Q+.1)*z
        f[0,4] -= 2
        rhs = decode(f)
        for label,delta in [('two_sided',(d-b)/2),
                            ('fourth_order',(a-8*b+8*d-e)/12)]:
            rows.append(dict(frame=t, scheme=label,
                             change_rms=np.sqrt(np.mean((d-w)**2)),
                             delta_rms=np.sqrt(np.mean(delta**2)),
                             rhs_rms=np.sqrt(np.mean(rhs**2)),
                             cosine=np.vdot(delta,rhs)/(np.linalg.norm(delta)*np.linalg.norm(rhs)),
                             projected_dt=np.vdot(delta,rhs)/np.vdot(rhs,rhs),
                             fit_residual=np.linalg.norm(delta-rhs*np.vdot(delta,rhs)/np.vdot(rhs,rhs))/np.linalg.norm(delta)))
    return rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    save("support.csv",summary(args.scratch))
    save("differences.csv",differences(args.scratch))
