"""Exact fixed-point subdivision of the entry cone."""
import ctypes as ct
from time import perf_counter
from spectral import *
lib=ct.CDLL(str(Path(__file__).with_name('libradial.so')))
ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
lib.radial_start.argtypes=[ptr,ct.c_int]
lib.radial_start.restype=ct.c_void_p
lib.radial_step.argtypes=[ct.c_void_p,ct.c_int,ptr]
lib.radial_step.restype=ct.c_int
lib.radial_end.argtypes=[ct.c_void_p]
lib.radial_end.restype=None

def dyad(x,k):
    v=x*(1<<k)
    a=int(v.lower().floor().unique_fmpz())
    b=int(v.upper().ceil().unique_fmpz())
    must(v>=a and v<=b,'fixed-point inclusion')
    return a,b
def constants(raw,k):
    return np.array([dyad(x,k) for x in raw['c']+raw['gaps']+raw['n']+[raw['stop'],raw['beta']]],dtype=np.int64)

def solve(data,band,guard,j,total,limit=200000000):
    t=perf_counter()
    params=constants(data,40)
    p=lib.radial_start(params,band)
    must(p,'checker creation')
    stats=np.zeros(16,dtype=np.int64)
    try:
        while True:
            state=lib.radial_step(p,50000,stats)
            if state!=0 or stats[3]>=limit:break
            guard.tick(j,total)
            if stats[3]%2000000==0:print(j,'nodes',stats[3],round(perf_counter()-t,1),flush=True)
    finally:lib.radial_end(p)
    if state==1:
        must(stats[3]==2*stats[band]-1,'complete binary partition')
        if band==0:must(stats[6]>0,'inner')
        if band==1:must(stats[5]>2*(1<<40),'positive derivative')
        if band==2:must(stats[13]+stats[14]==stats[band],'outer')
    return dict(status=state,case=data['name'],wave=data['wave'],band=band,boxes=stats[band],
                nodes=stats[3],max_depth=stats[4],checked_edges=stats,dyadic_params=params,scale=40,
                seconds=perf_counter()-t)

def main(pilot=False):
    out=FOLDER/('pilot' if pilot else 'cone')
    guard=Guard(out)
    idx=0
    for name in ('reference','protected'):
        for wave in range(3):
            d=case(name,wave)
            for band in range(3):
                path=out/f'{name}_{wave}_{band}.json'
                if not pilot and path.exists() and read(path)['status']==1 and read(path)['dyadic_params']==constants(d,40).tolist():result=read(path)
                else:
                    result=solve(d,band,guard,idx,18,1000000 if pilot else 200000000)
                    save(path,result)
                idx+=1
                print(idx,result['status'],result['boxes'],result['max_depth'],
                     np.round(np.array(result['checked_edges'][5:11])/(1<<40),6),round(result['seconds'],2),flush=True)
                guard.tick(idx,18,True)
            if pilot:return

if __name__=='__main__':main('--pilot' in sys.argv)
