"""Material and optical coordinates for the fixed six-element anchor and front families."""
from pathlib import Path
import numpy as np, json, hashlib
import reserves as lens

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,doc):Path(p).write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
glass={**read('glass.json'),**read('runs/q4_catalog.json')['new']}
excluded=set(read('excluded.json'))
names=list(glass)
G=np.array(list(glass.values()))
ok=[j for j,n in enumerate(names) if n not in excluded]
catalogue=np.array(ok)[np.unique(G[ok],axis=0,return_index=True)[1]]
assert len(catalogue)==1501
def coord(g):
    f,d,c=np.moveaxis(g,-1,0)
    return np.stack((20/d,50*(f-c)/(d-1),1350*(.3*f-d+.7*c)/(d-1)),axis=-1)
def inverse(h):
    a,b,p=np.moveaxis(h,-1,0)
    d=20/a
    return np.stack((d+(d-1)*(p/1350+.70*b/50),d,d+(d-1)*(p/1350-.30*b/50)),axis=-1)
h=coord(G)
def transform(z,g0,g1):
    x=z.copy()
    x[...,:12]*=np.repeat((g0[...,1]-1)/(g1[...,1]-1),2,axis=-1)
    x[...,12:23:2]*=g1[...,1]/g0[...,1]
    return x
def pack(z,g):
    x=transform(z,g,np.full_like(g,1.65))
    return np.concatenate((x,coord(g).reshape(*x.shape[:-1],18)),axis=-1)
def unpack(x):
    g=inverse(x[...,25:].reshape(*x.shape[:-1],6,3))
    return transform(x[...,:25],np.full_like(g,1.65),g),g
def unpack_fixed(x,i):return transform(x[...,:25],np.full_like(G[i],1.65),G[i])
def load(key='fixed2'):
    d=read('models/'+key+'.json')
    i=np.array([names.index(k)for k in d['ids']])
    return np.asarray(d['z']),i,d
def baseline(key='fixed2'):
    z,i,d=load(key)
    return pack(z,G[i]),i,d
def cfg(d):
    return dict(gap=d.get('gap',.0002),reserve=d.get('reserve',.000002),cement=d.get('cement',False),fno=d.get('fno',4.0799998),
                rim_scale=d.get('rim_scale',1.000003),rim_extra=d.get('rim_extra',.00001))
def trace(x,d,k,raw=False):
    z,g=unpack(x)
    y,a=lens.trace(np.r_[z,d.get('efl',49.500002)],g,k,cfg(d))
    if raw:return y,a
    y[:-41]*=1e3
    return y[:-41],y[-41:-1]
def measure(z,i,d,k=7):
    y,a=lens.trace(np.r_[z,d.get('efl',49.500002)],G[i],k,cfg(d))
    return float(np.linalg.norm(y[:-41])*1e3),float(np.min(y[-41:-1]))
geoid=np.r_[1:23,24];free=np.r_[geoid,25:43]
metric=np.r_[[1.]*12,[.2]*11,0.,1.,[1.]*18]
def desc(i):return [names[t]for t in i]
def exact_identifier(i):return tuple(tuple(G[t])for t in i)
def slack_names():
    return [a+'['+str(j)+']'for j in range(12)for a in ('axis','edge','cap')]+['left','right','track','fraction']

