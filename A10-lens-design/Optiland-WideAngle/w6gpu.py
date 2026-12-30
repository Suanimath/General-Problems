"""W6 GPU-only merit, constrained continuation and catalogue search.

Run via ../o6submit.sh from Optiland-WideAngle. The host loads tables and
schedules CUDA kernels. No CPU scoring, optical arithmetic, sorting or fitting.
"""
from array import array
import argparse
from functools import lru_cache
import json
from pathlib import Path
import time
from o6host import cp, ident, pulse

NV,NZ,NY,NC = 86,29,16,127
LAGS = 66
QKEYS = 'M0T M0S M10T M10S M20T M20S M30T M30S proxy Tmin slack bad min_step iterations distmax aligned'.split()
FLAGS = ('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true')

@lru_cache(maxsize=20)
def read(f):
    return json.loads(Path(f).read_bytes())

def save(f, doc):
    p = Path(f)
    temp = p.with_suffix('.w6.tmp')
    temp.write_text(json.dumps(doc, indent=1, allow_nan=False)+'\n')
    temp.replace(p)

def upload(x):
    buf=array('d',x)
    vec=cp.empty(len(buf),cp.float64)
    vec.data.copy_from_host(buf.buffer_info()[0],vec.nbytes)
    return vec

def get(x):
    assert x.flags.c_contiguous and x.dtype==cp.float64
    buf=array('d')
    buf.frombytes(bytes(x.nbytes))
    x.data.copy_to_host(buf.buffer_info()[0],x.nbytes)
    return buf.tolist()

def flat(tab):
    return [a for g in tab for a in g]

def lens(s):
    assert len(s['phys'])==37 and len(s['ns'])==len(s['al'])==8
    return list(s['phys'])+flat(s['ns'])+flat(s['al'])+[0.]

def unpack(row):
    return dict(phys=row[:37],ns=[row[i:i+3] for i in range(37,61,3)],
                al=[row[i:i+3] for i in range(61,85,3)])

def getstate(key):
    if key.endswith('.json'):
        return read(key)
    if key in ('s4ash',):
        S=read('models/'+key+'.json')
        ids=S['ids']
        glass=read('glass.json')
        bulk=read('runs/bulk_power.json')['known']
        return dict(phys=S['physical'],glass=ids,ns=[glass[k] for k in ids],al=[bulk[k] for k in ids])
    if Path('runs/w5_'+key+'.json').is_file():
        return read('runs/w5_'+key+'.json')
    for f in ('runs/w5_pressure.json','runs/w5_pressure2.json','runs/w5_pressure3.json'):
        T=read(f)
        if key in T:
            if 'S' in T[key]:return T[key]['S']
            U=dict(T[key]['state'])
            U['phys']=T[key]['out']['detail']['phys']
            return U
    raise KeyError(key)

def buildfiles(options,extra):
    return options+'\n'+'\n'.join(Path(f).read_text() for f in
                           ('w6ray.cuh','w6quad.cuh','w6eval.cuh',*extra))

class Core:
    def __init__(self,order=(7,9,6,8),rim=16,extra=(),move=False,air=False,guide=False,
                 adapt=None,env_size=51):
        self.order=order
        self.rim=rim
        r,a,n,m=order
        self.np=r*a
        self.ng=n*m
        self.nq=2*self.ng
        self.nr=8*(3*self.nq+1)
        assert self.np+5+rim<=256 and self.nq<=256
        self.wt=128 if self.np+5+rim<=128 and self.nq<=128 else 256
        defs='\n'.join('#define '+k+' '+str(v) for k,v in zip(('RN','AN','NL','ML','RIM'),(*order,rim)))
        if move:defs+='\n#define W6_BLEND 1'
        if guide:defs+='\n#define W6_GUIDE 1'
        if air:defs+='\n#define W6_AIR 1'
        self.nz=31 if air else NZ
        self.ns=2*self.nz+1
        source=buildfiles(defs,extra)
        self.env_size=env_size
        self.mod=cp.RawModule(code=adapt(source) if adapt else source,options=FLAGS,backend='nvrtc')
        self.func={}
        self.K=self.call
        self.xy=cp.empty((self.np,2))
        A=cp.empty(n+m)
        rows=cp.empty((LAGS,256,self.ng+2))
        weights=cp.empty((LAGS,self.ng+2))
        self.ops=cp.empty((LAGS,self.np,self.nq,2))
        self.mass=cp.empty((LAGS,self.nq))
        self.K('nodes',(1,),self.wt,A,self.xy)
        self.K('gridrows',(256,LAGS),256,A,rows)
        self.K('gridweights',(self.ng+2,LAGS),256,rows,weights)
        self.K('gridmatrix',(self.nq,LAGS),self.wt,A,weights,self.ops,self.mass)
        pulse(force=True)

    def call(self,name,grid,block,*params):
        if name not in self.func:self.func[name]=self.mod.get_function(name)
        packed=tuple(cp.int32(q) if type(q) is int else cp.float64(q) if type(q) is float else q for q in params)
        self.func[name](grid,(block,),packed)

    def init(self,seeds):
        b=len(seeds)
        inp=upload(flat([lens(s) for s in seeds])).reshape(b,NV)
        states=cp.empty_like(inp)
        z=cp.empty((b,self.nz))
        self.K('init0',(b,),1,inp,states,z)
        return states,z

    def evaluate(self,states):
        b=len(states)
        K=self.K
        env=cp.zeros((b,self.env_size))
        refs=cp.empty((b,12,6))
        waves=cp.empty((b,12,self.np,2))
        E=cp.empty((b,12))
        q=cp.empty((b,24,2,self.nq,2))
        blend=cp.empty((b,24))
        c=cp.empty((b,NC))
        quality=cp.empty((b,NY))
        residual=cp.empty((b,self.nr))
        aligned=cp.empty((b,8))
        K('launch',(b,13),self.wt,states,self.xy,env,refs,waves)
        K('geom',(b,),1,states,env,c,quality)
        K('energy',(b,12),self.wt,self.ops,self.mass,waves,E)
        K('pairs',(b,24),self.wt,self.ops,self.mass,waves,E,refs,q,blend,env)
        K('residual',(b,8),self.wt,q,blend,residual,quality,aligned,env)
        K('finalize',(b,),1,E,aligned,env,quality)
        return residual,c,quality

def pilot(args):
    keys=args.source
    seeds=[getstate(k) for k in keys]
    D={'device':ident(),'mode':'CUDA FP64 search proxy only','sources':keys,'checks':[]}
    print(D,flush=True)
    for order,rim in [((7,9,6,8),16),((10,12,8,10),32)]:
        core=Core(order,rim)
        states,z=core.init(seeds)
        b=len(states)
        chk=cp.empty((b,2))
        r,c,q=core.evaluate(states)
        core.K('rescheck',(b,),256,r,q,chk)
        pulse(force=True)
        rows={}
        for i,k in enumerate(keys):
            rows[k]=dict(zip(QKEYS,get(q[i])),residual_check=get(chk[i]),geometry=get(c[i]))
            print(k,rows[k]['proxy'],rows[k]['Tmin'],rows[k]['slack'],rows[k]['bad'],rows[k]['residual_check'],flush=True)
        D['checks'].append(dict(order=order,rim=rim,rows=rows))
        save(args.out,D)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('job',choices=['pilot','optimize'])
    p.add_argument('--source',nargs='+',default=['s4ash','KWp3','KTp2','vH7','vI1','zH70','zN0','zP1','zQ1'])
    p.add_argument('--out',required=True)
    p.add_argument('--steps',type=int,default=10)
    args=p.parse_args()
    if args.job=='pilot':pilot(args)
    else:
        from w6opt import experiment
        experiment(args)
if __name__=='__main__':main()
