"""Independent CPU-only reconstruction of sealed KF256 forecast errors.

Only the 0:6 and 250:256 windows are interpreted. Whole-file hash reads bytes.
"""
import ast
import hashlib
import os

import numpy as np

from sealed import ORIGINS, digest, require

SIZE = 3932160128
MD5 = "279615153b2b637ddf6909f03155c485"
SHAPE = (30,500,256,256)
FRAME = 256*256*4


def source_windows(path, run):
    with path.open("rb",buffering=0) as f:
        before = os.fstat(f.fileno())
        require(before.st_size==SIZE,"test size")
        sums = hashlib.md5(usedforsecurity=False),hashlib.sha256()
        while data := f.read(8*1024**2):
            for h in sums:
                h.update(data)
        require(sums[0].hexdigest()==MD5 and sums[1].hexdigest()==run["source"],
                "Zenodo MD5 or manifest SHA-256 mismatch")
        head = os.pread(f.fileno(),128,0)
        require(head[:10]==b"\x93NUMPY\x01\x00v\x00" and
                ast.literal_eval(head[10:].decode().strip())=={
                    "descr":"<f4","fortran_order":False,"shape":SHAPE},"NPY header")
        raw_ids,fine = {},{}
        for start in ORIGINS:
            wh = np.zeros((30,6,64,64),complex)
            for traj in range(30):
                pos = 128 + (traj*500+start)*FRAME
                sample = os.pread(f.fileno(),6*FRAME,pos)
                require(len(sample)==6*FRAME,"truncated time window")
                raw_ids[start,traj] = digest(sample[:FRAME])
                raw = np.frombuffer(sample,"<f4").reshape(6,256,256).astype(float)
                # Axes remain [x,y]. Full complex FFT and centered frequency
                # squares avoid the mainline's transposed rFFT and resize path.
                dft = np.fft.fftshift(np.fft.fft2(raw),axes=(-2,-1))/256**2
                wh[traj] = dft[:,96:160,96:160]
            fine[start] = wh
        after = os.fstat(f.fileno())
        require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),
                "test file changed during audit")
    return fine,raw_ids


def norm(a):
    return np.sqrt(np.sum(abs(a)**2,axis=(-2,-1)))


class Grid:
    def __init__(self,n):
        self.n = n
        self.k = k = n//2
        f = np.arange(-k,k)
        self.q = f[:,None]**2+f[None,:]**2
        self.g = np.exp(-(2*np.pi/n)**2*self.q/6.)
        self.inv = np.divide(1.,self.q,out=np.zeros_like(self.g),where=self.q!=0)
        self.shell = np.floor(np.sqrt(self.q)+.5).astype(int).ravel()

    def reference(self, fine):
        k = self.k
        w = fine[...,32-k:32+k,32-k:32+k]*self.g
        w[...,0,:] = 0.
        w[...,:,0] = 0.
        w[...,k,k] = 0.
        return w

    def fields(self,w):
        centered = np.fft.ifftshift(w,axes=(-2,-1))
        a = np.fft.ifft2(centered)*self.n**2
        require(np.max(abs(a.imag))<1.e-11,"complex reference field")
        return a.real

    def spectrum(self,w):
        z = .5*abs(w)**2
        def shells(a):
            rows = a.reshape(-1,self.n**2)
            vals = np.array([np.bincount(self.shell,weights=r)[1:self.k+1] for r in rows])
            return vals.reshape(*a.shape[:-2],self.k)
        return shells(z*self.inv),shells(z)

    def score(self, forecast, target):
        # Real-space primary error; independently cross-check full Parseval.
        physical = (np.fft.irfft2(forecast)*self.n**2).swapaxes(-2,-1)
        truth = self.fields(target)
        w = np.fft.fftshift(np.fft.fft2(physical),axes=(-2,-1))/self.n**2
        reencoded = np.fft.ifftshift(w,axes=(-2,-1)).swapaxes(-2,-1)[...,:self.k+1]
        hermitian = float(np.max(norm(reencoded-forecast)/norm(forecast)))
        werr = norm(physical-truth)/norm(truth)
        parseval = float(np.max(abs(werr - norm(w-target)/norm(target))))
        require(parseval<5.e-13 and hermitian<5.e-12,("Parseval or symmetry",parseval,hermitian))
        require(np.max(werr[:,0])<1.e-14,"coarse inputs differ")
        vel = norm((w-target)*np.sqrt(self.inv))/norm(target*np.sqrt(self.inv))
        corr = np.sum(physical*truth,axis=(-2,-1))/(norm(physical)*norm(truth))
        energy = np.sum(abs(w)**2*self.inv,axis=(-2,-1))
        z = norm(physical)**2
        ratios = [float(np.max(s/s[:,0:1])) for s in (energy,z)]
        require(max(ratios)<=100.,"unflagged archived energy/enstrophy excess")
        p1,p2 = self.spectrum(w)
        q1,q2 = self.spectrum(target)
        def spec(a,b):
            return np.linalg.norm(a-b,axis=-1)/np.linalg.norm(b,axis=-1)
        def avg(a):
            return (a[:,0]+2*a[:,1:-1].sum(axis=1)+a[:,-1])/(2*(a.shape[1]-1))
        series = dict(vorticity=werr,velocity=vel,correlation=corr,
                      spectrum_E=spec(p1,q1),spectrum_Z=spec(p2,q2))
        window = dict(window_E=spec(avg(p1),avg(q1)),window_Z=spec(avg(p2),avg(q2)))
        validation = dict(initial=float(np.max(werr[:,0])),parseval=parseval,
                          hermitian=hermitian,energy_factor=ratios[0],enstrophy_factor=ratios[1])
        return series,window,validation,physical[:,1].copy(),norm(truth[:,1])


def forecasts(cache, n, k, start, m, ids, length, entries, raw_ids):
    p = cache / f"N{n}-k{k}-t{start}-{m}.npy"
    data = np.load(p,allow_pickle=False)
    require(data.shape==(len(ids),length+1,n,n//2+1) and data.dtype==np.dtype("<c16")
            and data.flags.c_contiguous,("cache shape",p.name))
    for offset,i in enumerate(ids):
        item = entries[n,k,start,m,i]
        pred = data[offset]
        require(digest(pred)==item["pred"] and digest(pred[0])==item["input"]
                and raw_ids[start,i]==item["raw"],("member SHA-256",p.name,i))
        require(np.max(abs(pred[1:]))<=float(item["peak"])*(1.+1.e-12),
                ("peak smaller than visible state",p.name,i))
    require(np.isfinite(data).all() and not np.any(data[...,0,0]) and
            not np.any(data[...,n//2,:]) and not np.any(data[...,:,-1]),
            ("DC, Nyquist or finiteness",p.name))
    return data
