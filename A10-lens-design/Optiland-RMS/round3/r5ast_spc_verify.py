"""Validate each physical cut against the unnormalized adjoint of all ray channels."""

import numpy as np
from r5ast_spc_phase import Five, read, qc, insert, host, write, channels


def examine():
    a = next(t["anchor"] for t in read("r5ast_spc7A")["trials"] if t.get("anchor", {}).get("strict"))
    q = Five.load(a["q"])
    rows = []
    for k in (0, 1, 2, 7, 8, 10):
        C = insert(q, k, 0.42, qc.catalogue[0])
        f = host(C.slot, a["level"], len(C.x))
        g = f.lib
        M = f.N * 30 + len(f.rad)
        test = None
        for b in [0.0, 1.0, -1.0, 2.0, -2.0, 3.0, 4.0]:
            raw = np.zeros((M, 9))
            g.capture(k + 1, raw.ctypes.data)
            try:
                r = f(C.withcurv(b), 26, 5, pair=k)
            finally:
                g.capture(-1, None)
            if r is None:
                continue
            y, s = r
            grad = channels(f, C, y[0], np.asarray(a["ac"]), np.asarray(a["mu"]))
            scale = 0.0065 / (qc.G[C.I[k // 2], 1] - 1.0) / f.S[-3]
            curve = scale * b
            mats = qc.G[C.I[k // 2]]
            wave = np.r_[np.arange(f.N * 15).repeat(2), np.argmax(f.rad, axis=1)] // f.N % 3
            n = mats[wave] if k % 2 else np.ones(M)
            m = np.ones(M) if k % 2 else mats[wave]
            exact = 0.5 * (f.raw[1 + k] - f.raw[2 + k])
            if test is None:
                test = raw.copy()
            x, Y, u, v, z, qx, qy, px, py = test.T
            h = x * x + Y * Y
            dx, dy, du, dv = px / n, py / n, -qx / n, -qy / n
            c = curve
            P = z - c * (x * u + Y * v)
            D = P * P - c * c * h
            dP = -(u * du + v * dv) / z - c * (x * du + Y * dv + u * dx + v * dy)
            dh = 2 * (x * dx + Y * dy)
            dD = 2 * P * dP - c * c * dh
            B = np.sqrt(D)
            S = np.sqrt(m * m - n * n * (1.0 - D))
            K = 1.0 / (P + B)
            W = h * K
            pred = (S - n * B) * (
                z * K * (W * (dP + 0.5 * dD / B) - dh)
                + W * (u * du + v * dv) / z
                + 0.5 * z * W * n * n * dD / (n * B * S)
            )
            mask = np.ones(len(pred), bool)
            mask[30 * f.N + k : 30 * f.N + k + 2] = False
            j = int(np.argmax(abs(pred - exact) * mask))
            vreal = C.p @ (y[1:] @ y[0] - s[1:, a["ac"]] @ a["mu"])
            correction = vreal / scale - grad @ exact
            err = dict(
                k=k,
                b=b,
                j=j,
                edge=j >= 30 * f.N,
                diff=abs(pred[mask] - exact[mask]).max(),
                expected=exact[j],
                actual=pred[j],
                row=test[j],
                identity=np.max(abs(raw[mask] - test[mask]), axis=0),
                objective_error=grad @ (exact - pred),
                correction=correction,
                scale=scale,
            )
            rows.append(err)
            print(
                k,
                b,
                j,
                f"{err['diff']:.5g}",
                f"{exact[j]:.5g}",
                f"{pred[j]:.5g}",
                np.round(err["identity"], 8).max(),
                f"{err['objective_error']:.5g}",
                f"{correction:.5g}",
            )
    write("r5ast_spc_verify", rows)


if __name__ == "__main__":
    examine()
