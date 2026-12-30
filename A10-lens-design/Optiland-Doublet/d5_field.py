"""Projective lower bound on the entire free-gap rear group. Candidate
solutions for preconditioning are not used to test eligibility."""
from d5_ax import *
from r3_fold import selected
def assemble():
    q=Path('r3_conic.cu').read_text()
    src=q.split('DX void constraints')[0]
    body=q[q.index('struct Conic {'):q.index('// Rows represent')]
    look='        return true;\n    }\n};'
    assert body.count(look)==1
    body=body.replace(look,'        return sharpen(f,rhs,weights);\n    }\n};')
    body=body.replace('struct Conic {','struct Conic {\n'+Path('r3_tighten.cu').read_text())
    return '\n'.join([Path('d5_aff.cu').read_text(),src,body,Path('d5_field.cu').read_text()])

def rays(key,nr,field,kinds=0):
    p=selected(nr,kinds)
    c,t,N,M,H,y=fread(key)
    X=Interval(p[:,0],p[:,1])*6.25
    Y=Interval(p[:,2],p[:,3])*6.25
    sa,ca=iv.sine_cosine(1.5*field)
    l,b,w,u,v,*_=front(c,t,N[:,None],X,Y,sa,ca)
    planes=np.ones_like(l.l)
    h=np.concatenate([pack(q*planes) for q in (l,b,w,w*u,w*v,X*sa,sa)],axis=2)
    Z=np.zeros((3,len(p),17))
    Z[:,:,:14]=h;Z[:,:,14]=np.arange(3)[:,None];Z[:,:,15:]=p[:,4:]
    return Z.reshape(-1,17)
class Field(AX):
    def __init__(self,d='d5_domain',nr=16,fields=(2,),relax=.002,ceiling=.004300650000000001,fullweight=False):
        super().__init__(d,assemble(),8)
        self.screen=self.module.get_function('screen5')
        self.solve=self.module.get_function('solve5')
        self.nr=nr;self.fields=fields;self.relax=relax;self.ceiling=ceiling
        self.fullweight=int(fullweight)
        self.table={}
        self.configure(nr,fields,relax)
    def configure(self,nr,fields,relax=.002,fullweight=False,ceiling=.004300650000000001):
        assert ceiling<=.004300650000000001
        self.nr=nr;self.fields=fields;self.relax=relax;self.ceiling=ceiling;self.fullweight=int(fullweight)
        for field in fields:
            if (nr,field)not in self.table:
                self.table[nr,field]=cp.asarray(rays(self.key,nr,field))
    def extra(self,x,c,b):
        super().extra(x,c,b)
        values=cp.zeros((b,44))
        diag=cp.full((b,4),cp.nan)
        for field in self.fields:
            q=self.table[self.nr,field]
            threads=32 if self.nr<=16 else 64
            pace(cp)
            self.screen((b,),(threads,),(self.tab,x,np.int32(b),c,self.saved,q,np.int32(len(q)),values,
                np.float64(self.relax),np.int32(self.fullweight)))
        pace(cp)
        self.solve(((b+63)//64,),(64,),(self.tab,x,np.int32(b),c,self.saved,values,diag,np.float64(self.ceiling)))
        self.diag=diag;self.gram=values
    def check0(self,n=150):
        self.points(n)
        hist=(self.nr,self.fields,self.relax,self.fullweight,self.ceiling)
        self.configure(1024,(0,1,2),.002,True)
        X=np.array([[iv.bracket(t).pair()for t in self.exact]])
        Y,flags=self.contract(X,4,21)
        self.check(Y)
        v,e,z,D=self.point[3],self.point[2],self.point[4],self.point[5]
        d=(self.info['y'][0]+self.info['y'][1])/2
        c=-v*z/(1.-z)*self.point[0]/np.mean(self.info['h'])
        scale=(.06*c)**2
        y=self.diag.get()[0,:2]/scale
        true=report(self.key)['score']
        print('singleton',y,true,'error band',y-true,'remainder',self.gram.get()[0,-2:]/scale,flush=True)
        assert np.max(abs(y-true))<1.e-6
        self.configure(*hist)
        return [float(y[0]),float(y[1])]
def main(tag='d5_ff0',start='d5_ax0',n='1',nr='16',fields='2',relax='.002',cap='120000',scale='1,.035,.006,.6,.7',d='d5_domain',ceiling='0.004300650000000001'):
    t0=time.monotonic()
    nr,fields=int(nr),list(map(int,fields))
    s=tuple(map(float,scale.split(',')))
    f=Field(d,nr,fields,float(relax),float(ceiling))
    X=f.load(start)
    rec=f.init(tag,start=start,nr=nr,fields=fields,depth=int(n),relax=float(relax),cap=int(cap),scale=s,ceiling=float(ceiling),check=f.check0())
    for j in range(int(n)+1):
        if j:
            X,which=cut(X,s)
        before=len(X)
        chunk=min(8192,max(32,262144//nr))
        X,flags=f.contract(X,2,14,chunk)
        f.check(X)
        e=edges(X)
        row=dict(k=j,before=before,after=len(X),split=unique(which)if j else {},flags=unique(flags),digest=digest(X),surround=e,
                 elapsed=time.monotonic()-t0)
        rec['history'].append(row)
        print(j,before,'->',len(X),'(r,c,v,z)',np.round(np.array(e)[[0,1,3,4]].ravel(),7),
              row['split'],round(row['elapsed'],2),flush=True)
        if len(X)>int(cap):break
    f.save(X,rec)
if __name__=='__main__':main(*sys.argv[1:])
