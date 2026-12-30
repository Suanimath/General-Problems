"""Directed free-gap rear-group screens with one real material per row.
Rows are keyed by indices into the certified spectral domain. Each job checks
its anchor against the documented single-pair chain. No pruning by rank.
"""
from d5_field import *
from collections import Counter
def shifter(src):
    for name in ['gap5','axis5','screen5','solve5']:
        text='__global__ void '+name+'('
        assert src.count(text)==1
        src=src.replace(text,text+'const int*sp,')
    assert src.count('p.init(row,table);')==2
    assert src.count('r.init(boxes+12*j,tab);')==1
    assert src.count('r.init(row,tab);')==1
    return src.replace('p.init(row,table);','p.init(row,table+510*sp[i]);').replace('r.init(boxes+12*j,tab);',
        'r.init(boxes+12*j,tab+510*sp[j]);').replace('r.init(row,tab);','r.init(row,tab+510*sp[j]);')
class Rear(Field):
    def __init__(self,domain='d5_glassdomain'):
        path=Path('runs/'+domain+'.npz')
        data=np.load(path);im=json.load(open('runs/'+domain+'.json'))
        assert hashlib.sha256(path.read_bytes()).hexdigest()==im['sha256']
        super().__init__(im['base'])
        assert im['input_hash']==self.info['sha256']
        self.glass_info=im
        self.src=shifter(self.src);self.module=make(self.src)
        self.kernel,self.ax,self.screen,self.solve=[self.module.get_function(k)for k in ('gap5','axis5','screen5','solve5')]
        self.tab=cp.asarray(data['table'])
        self.all=data['boxes'];self.spectrum=data['spectrum']
        assert self.tab.shape==(len(self.all),255,2)
        self.counters=Counter()
    def process(self,Y,J,rounds=3,shots=21,axis=0,rays=0,view='2',relax=.002,limit=.0043005729001):
        if rays:self.configure(rays,list(map(int,view)),relax,False,limit)
        batch=16384 if not rays else min(2048,max(32,131072//rays))
        flags=np.full(len(J),-1,np.int32)
        for lo in range(0,len(J),batch):
            sl=slice(lo,lo+batch)
            q=cp.asarray(np.ascontiguousarray(J[sl],np.int32))
            x=cp.asarray(np.ascontiguousarray(Y[sl]))
            n=len(x);b=np.int32(n);z=cp.empty(n,np.int32)
            pace(cp);blocks=((n+63)//64,)
            self.kernel(blocks,(64,),(q,self.tab,self.p,x,z,b,np.int32(rounds),np.int32(shots)))
            if axis:
                pace(cp);saved=cp.empty((n,2))
                self.ax(blocks,(64,),(q,self.tab,self.rad,x,z,b,np.int32(axis),saved))
            if rays:
                assert axis
                values=cp.zeros((n,44));diag=cp.empty((n,4))
                for field in self.fields:
                    w=self.table[rays,field]
                    pace(cp)
                    self.screen((n,),(32 if rays<=16 else 64,),(q,self.tab,x,b,z,saved,w,np.int32(len(w)),values,
                        np.float64(relax),np.int32(0)))
                pace(cp)
                self.solve(blocks,(64,),(q,self.tab,x,b,z,saved,values,diag,np.float64(limit)))
            Y[sl]=x.get();flags[sl]=z.get()
        assert not np.any(flags<0),unique(flags)
        y=Y[flags==0];j=J[flags==0]
        assert np.all(y[:,:,0]<=y[:,:,1]) and np.isfinite(y[:,:5,:]).all()
        self.counters['trials']+=len(Y);self.counters['field_input']+=len(Y)*rays*len(view)*3
        return y,j,flags
    def validate(self):
        anchor=self.arr.copy()
        vals=[]
        for start,end,par in [('-','d5_gap0',{}),('d5_gap0','d5_ax0',dict(rounds=2,shots=15,axis=16)),
                              ('d5_ax0','d5_ff0',dict(rounds=2,shots=14,axis=8,rays=16,limit=.004300650000000001))]:
            row=json.load(open('runs/'+end+'.json'))['history'][0]
            X=anchor.copy() if start=='-' else self.load(start)
            # The field step uses a full archive, so only check a small
            # singleton at that level here. The bulk can be replayed separately.
            if end=='d5_ff0':
                X=np.array([[iv.bracket(t).pair()for t in self.exact]])
            y,j,v=self.process(X,np.zeros(len(X),np.int32),**par)
            self.check(y)
            if end!='d5_ff0':assert digest(y)==row['digest']
            vals.append([start,end,len(y),digest(y)])
        return vals

# stage count is number of bisections, first application is without one
base=(1.,.035,.006,.6,.15)
s1=(1.,.035,.006,.6,.7)
s2=(1.,.025,.012,.9,.7)
s3=(1.,.016,.02,.58,1.)
path=[
    (26,base,(3,21,0,0,'2',.002)),
    (5,base,(2,15,16,0,'2',.002)),
    (4,s1,(2,14,8,8,'2',.003)),
    (4,s1,(2,14,8,32,'20',.002)),
    (3,s1,(2,14,8,128,'201',.0018)),
    (2,s2,(2,14,8,512,'201',.0013)),
    (5,s3,(2,14,8,1024,'201',.001)),
    (8,s3,(2,14,8,1024,'201',.0008))]
def sequence(a,kind,offset,size):
    from d4_front import V
    b=G[a.spectrum]
    v=V[a.spectrum]
    w=(b[:,1]-b[:,2])/(b[:,0]-b[:,2])
    loss=((v-v[0])*.05)**2+((b[:,1]-b[0,1])*25)**2+((w-w[0])*45)**2
    ix=np.argsort(loss)
    if kind=='sample':
        ix=np.r_[ix[1:6],ix[np.round(np.linspace(6,len(b)-1,size-5)).astype(int)]]
    if kind=='far':ix=ix[::-1]
    if kind=='shuffle':ix=np.random.default_rng(250141).permutation(ix[1:])
    if kind=='near':ix=ix[1:]
    return ix[offset:offset+size].astype(np.int32)
def run(tag='d5_rearS',kind='sample',size='15',offset='0',depth='6',maximum='90000',domain='d5_glassdomain'):
    tic=time.monotonic()
    h=Rear(domain);proof=h.validate()
    key=sequence(h,kind,int(offset),int(size))
    assert len(np.unique(key))==len(key)
    print('ready',len(key),'indices',key[:14],flush=True)
    d=h.init(tag,kind=kind,size=int(size),offset=int(offset),maxdepth=int(depth),cap=int(maximum),ceiling=.0043005729001)
    d.update(glass_source=h.glass_info['sha256'],checks=proof,indices=key.tolist(),
             spectra=[names[i]for i in h.spectrum[key]])
    X=h.all[key].copy();J=key
    for level,(count,scale,args) in enumerate(path[:int(depth)]):
        for k in range(count+1):
            if k:
                if len(X)*2>int(maximum):break
                X,_=cut(X,scale);J=np.repeat(J,2)
            n=len(X)
            X,J,flags=h.process(X,J,*args)
            row=dict(stage=level,k=k,scale=list(scale),args=list(args),before=n,after=len(X),pairs=len(np.unique(J)),flags=unique(flags),
                     elapsed=time.monotonic()-tic,states=digest(X),material=digest(J))
            d['history'].append(row)
            if not len(X) or k==count or level>=2 or not k%5:
                print(level,k,n,'->',len(X),'glasses',row['pairs'],round(row['elapsed'],1),flush=True)
            if not len(X):break
        d.update(pending=unique(J),counters=h.counters,elapsed=time.monotonic()-tic)
        f=Path('runs/'+tag+'_buffer.npz')
        np.savez_compressed(f,boxes=X,labels=J,glass=h.spectrum[J]);f.replace('runs/'+tag+'.npz')
        Path('runs/'+tag+'.json').write_text(json.dumps(d,indent=1)+'\n')
        if not len(X):break
    print('unresolved',d['pending'],'seconds',d['elapsed'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])

