"""Continue one billed LDG population. Development comes before held-out runs.
No importing completed-run scores, public templates or cross-seed prescriptions.
"""
from ld_inputs import watch,DATA,require,os
from argparse import ArgumentParser
import re

VERS='joint-1'
OPEN_SHAPES=tuple(range(1,10))
TARGET=(1.6,.65,.0178)
METHODS=('left','full','both','scalar','uncompensated','nearest','fixed','single','direct','matrix')
def arguments():
    p=ArgumentParser(description=__doc__)
    p.add_argument('out');p.add_argument('prefix')
    p.add_argument('--method',choices=METHODS,default='left')
    p.add_argument('--cap',type=int)
    p.add_argument('--debug-no-replay',action='store_true')
    a=p.parse_args()
    require(all(re.fullmatch(r'[a-zA-Z0-9_-]+',s) for s in (a.out,a.prefix)),'output name')
    source=DATA/a.prefix;out=DATA/a.out
    require(not out.exists(),'fresh run only')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('JAX_PLATFORMS')=='cpu','CPU only')
    require(len(os.sched_getaffinity(0))==1,'single search core')
    return a

if __name__=="__main__":
    options=arguments()
    accesses=watch(DATA/options.prefix,DATA/options.out)

from half_pair import *
from continuous import snap

def clean(row):
    return {k:v for k,v in row.items()if k in
        ('ids','value','source','origin','stream','tag','ranking','name','estimate','train','depth','rank')}
def stable(row):
    return tuple(np.sign(row['z'][:10]).astype(int)),tuple(canonical()[row['ids']].tolist())
def lens_of(prop):
    z,g=point(prop)
    return dict(z=z,ids=g,value=prop['F'])

class Continuation:
    def __init__(self,src,out,method,cap=None,*,accel=None,total=25000000):
        self.out=out
        self.first,self.caps=inputs(src,total)
        self.method=method
        self.fixed=method=='fixed'
        self.guard=Guard(out) if accel is None else None
        self.M=M=Meter(self.caps,self.guard)
        self.G=min(M.soft,cap)if cap is not None else M.soft
        if accel is None:self.L=Search(M,shop=TARGET)
        else:
            from gpu_bundle import DeviceSearch
            self.L=DeviceSearch(accel,M,shop=TARGET)
        self.milestones=[];self.traces=[];self.seen=set()
        self.anchors=[];self.pool=[];self.selected=[]
        self.seed=self.first['seed']
        self.how=method if method in ('nearest','scalar','uncompensated','single')else'joint'
        self.transport=method if method in ('both','full') else 'left'
        self.preset=cap
        self.origins=[]
    def checkpoint(self,name,rows):
        row=dict(label=name,top=[clean(r) for r in sorted(rows,key=lambda r:r['value'])[:10]],count=len(rows),
               budget=self.M.snapshot(),nominations=len(self.L.nomination))
        self.milestones.append(row)
        print('phase',name,'starts',len(rows),'best',row['top'][0]['value']if rows else None,
              'actual',self.M.snapshot(),'proposals',len(self.L.proposals),flush=True)
        save(self.out/'progress.json',self.milestones)
    def phase(self,name,frac):
        self.M.soft=int(frac*self.G)
        self.M.mark(name,ceiling=self.M.soft)
    def save(self,reason):
        self.L.store(self.out,method=self.method,jac_limit=self.G,version=VERS,
                seed=self.seed,milestones=self.milestones,reason=reason,exchange=self.traces,
                anchors=self.anchors,origins=self.origins)
    def refine(self,entry,tag,jmax,*,unlock=False,relax=False,aim=False,mu=.0015,
               steps=None,which='5c',pivot=0):
        L=self.L
        L.real_stop=aim
        t=L.local(entry['z'],steps or 2*jmax+3,tag,which,relax=relax,
                  unlock=OPEN_SHAPES if unlock else (),mu=mu,limit=jmax,pivot=pivot,
                  rim=9 if which=='7b' else 5)
        L.real_stop=False
        if t is None:return None
        z,value=t
        if not np.isfinite(value):return None
        return dict(entry,z=z,value=value,tag=tag)
    def legalize(self,row):
        try:
            z=snap(row['z'],self.L,pivot=0)
            if not np.isfinite(z).all() or z[0]<.05:return None
            return dict(row,z=z)
        except ArithmeticError:return None
    def relax(self):
        L=self.L
        L.beta=.018;L.lat=.06;L.shop=None
        self.phase('start',.10)
        candidates=[]
        if self.method!='matrix':
            candidates=direct(self.first)
        if self.method!='direct':
            new,record=bank(L,self.first,self.fixed,keep=36)
            self.traces.append(dict(kind='start',detail=record))
            # Alternation prevents a small gradient quota from excluding a source.
            cc=[]
            for i in range(max(len(candidates),len(new))):
                if i<len(candidates):cc.append(candidates[i])
                if i<len(new):cc.append(new[i])
            candidates=cc
        self.origins=candidates
        relax=not self.fixed
        remaining=lambda:self.M.available()[1]
        def domain(rows,k,g):
            return spaced(rows,k,g,quota=max(3,k//2))
        a=[]
        quota=max(3,min(15,remaining()//max(1,len(candidates))))
        for t in candidates:
            if remaining()<2:break
            q=self.refine(t,'shell',quota,unlock=True,relax=relax,mu=.006)
            if q:a.append(q)
        self.checkpoint('shell',a)
        self.phase('continue',.195)
        b=[]
        L.shop=(1.2,.55,.032)
        L.beta=.035;L.lat=.20
        n=min(18,max(4,remaining()//32))
        for t in domain(a,n,1.65):
            q=self.refine(t,'moderate',min(50,max(4,remaining()//max(1,n-len(b)))),
                          unlock=True,relax=relax,mu=.0028)
            if q:b.append(q)
        self.checkpoint('moderate',b)
        self.phase('sign',.296)
        L.shop=TARGET;L.beta=.07;L.lat=.60
        c=[]
        n=min(12,max(4,remaining()//54))
        for t in domain(b,n,1.2):
            if remaining()<4:break
            q=self.refine(t,'cross',min(45,max(3,remaining()//max(1,n-len(c))-20)),
                          unlock=True,relax=relax,mu=.0017)
            if q is None:q=t
            q=self.legalize(q)
            if q is None:continue
            a1=self.refine(q,'lock',20,relax=relax,mu=.0016)
            if a1:c.append(a1)
        self.checkpoint('lock',c)
        self.phase('footprint',.366)
        d=[]
        n=min(len(c),10,max(4,remaining()//52))
        for t in domain(c,n,.72):
            if remaining()<2:break
            q=self.refine(t,'footprint',min(40,max(6,remaining()//(2*max(1,n-len(d))))),
                          aim=True,relax=relax,mu=.0015)
            if q:d.append(q)
        # Preserve a limited number of nominal starts for difficult footprints.
        chosen=d+sorted(c,key=lambda r:r['value'])[:3]
        self.anchors=domain(chosen,12,.30)
        self.anchors.sort(key=lambda x:x['value'])
        self.checkpoint('footprint',self.anchors)
        self.save('after relaxation')
    def nominate(self,item,tag):
        s=self.L.nominate(item['z'],item['ids'],tag)
        if s is None:return False
        t=dict(item,**{k:s[k]for k in ('name','estimate','train')},value=s['train'])
        self.selected.append(t);self.seen.add(stable(t))
        return True
    def transform(self,item,index,keep=22,extra=False):
        if self.fixed:return [item]
        which=self.how
        style=index%4
        shape=self.transport
        mu,tau=[(.00032,.00016),(.00058,.00019),(.00020,.00009),(.00085,.00025)][style]
        n=256 if not extra else 360
        # Only exclude identical sets in the same discrete sign chamber.
        chamber=tuple(np.sign(item['z'][:10]).astype(int))
        blocked={t[1]for t in self.seen if t[0]==chamber}
        try:
            fits,meta=exchange(self.L,item['z'],how=which,transport=shape,count=n,
                           width=15 if which=='single' else 11,style=style,keep=keep,
                           power=[.8,.45,1.,.12][style],length=[.4,.0,.8,.5][style],
                           k=480,mu=mu,tau=tau,seen=blocked,passes=2)
        except (ArithmeticError,ValueError,np.linalg.LinAlgError) as err:
            self.traces.append(dict(kind=which,step=index,issue=str(err)))
            return []
        src=item.get('source','replacement')
        par=item.get('name',item.get('origin'))
        self.traces.append(dict(kind=which,step=index,source=src,parent=par,detail=meta,
                     best=[clean(y)for y in fits[:5]]))
        return [dict(y,source=src,origin=par)for y in fits]
    def fit_discrete(self,item,j1,j2,tag):
        # Two stages use independent, metered geometry derivatives.
        t=self.refine(item,tag+'_nominal',j1,mu=.0019)
        if not t:return
        ok=self.nominate(t,tag+'_nominal')
        self.pool.append(t)
        if not ok or t['value']<7.e-5:
            u=self.refine(t,tag+'_stop',j2,mu=.0012,aim=True)
            if u:self.nominate(u,tag+'_stop')
    def sort_elite(self,by='value'):
        seen=set();res=[]
        for v in sorted(self.selected,key=lambda x:x[by]):
            key=stable(v)
            if key not in seen:res.append(v);seen.add(key)
        return res
    def project(self):
        self.phase('project',.645)
        originals=self.anchors
        if self.fixed:
            for t in originals:self.fit_discrete(t,18,18,'fixed')
        else:
            trays=[self.transform(entry,k,keep=24)for k,entry in enumerate(originals)
                    if self.M.available()[1]>0]
            for layer in range(max(map(len,trays),default=0)):
                for rows in trays:
                    if len(rows)<=layer:continue
                    t=rows[layer]
                    if stable(t) in self.seen:continue
                    if self.M.available()[1]<2:break
                    self.fit_discrete(t,10,7,'project')
                if self.M.available()[1]<2:break
        self.checkpoint('project',self.sort_elite())
        self.save('after first projection')
    def alternatives(self,roundnum):
        if self.fixed or self.how=='nearest':
            # Invest any surplus in new geometries, not free repeated nominations.
            q,detail=bank(self.L,self.first,self.fixed,keep=12,exponent=12,take=512,stream=roundnum+1)
            self.traces.append(dict(kind='more',detail=detail))
            bag=[]
            for item in q[:6]:
                if self.M.available()[1]<4:break
                t=self.refine(item,'repeat',35,relax=not self.fixed,unlock=True,mu=.004)
                if not t:continue
                t=self.legalize(t)
                if not t:continue
                h=self.refine(t,'repeat_lock',28,relax=not self.fixed,mu=.002)
                if not h:continue
                bag.extend(self.transform(h,roundnum%4))
            return bag
        a=self.sort_elite('value' if roundnum%3 else 'estimate')
        if not a:a=sorted(self.pool,key=lambda r:r['value'])[:5]
        if not a:a=self.anchors
        if not a:return []
        index=[0,0,1,0,2,1,3,0,4][roundnum%9]%len(a)
        return self.transform(a[index],roundnum,keep=30,extra=True)
    def improve(self):
        self.phase('iterate',.912)
        free=lambda:self.M.available()[1]
        for rep in range(44):
            if free()<4 or self.M.available()[0]<450000:break
            batch=self.alternatives(rep)
            for t in batch[:8]:
                if free()<4:break
                if stable(t)in self.seen and not self.fixed:continue
                self.fit_discrete(t,11,8,'improve')
        self.checkpoint('iterate',self.sort_elite())
    def polish(self):
        self.phase('fine',1.)
        prior=self.sort_elite('estimate')
        if not prior:prior=sorted(self.pool,key=lambda r:r['value'])
        self.L.beta=.03;self.L.lat=.38
        for item in prior[:28]:
            if self.M.available()[1]<2:break
            y=self.refine(item,'polish',28,mu=.00072,aim=True,which='7b')
            if y:self.nominate(y,'fine')
        self.checkpoint('final',self.sort_elite('estimate'))
    def run(self):
        reason='end'
        try:
            self.relax()
            self.project()
            self.improve()
            self.polish()
        except Exhausted as err:reason=str(err)
        self.save(reason)

def main(a,access):
    source=DATA/a.prefix;out=DATA/a.out
    branch=Continuation(source,out,a.method,a.cap)
    branch.run()
    save(out/"reads.json",access)
    if not a.debug_no_replay:
        replay=author_call(out)
        save(out/'original.json',replay)
        print('replay',replay)
if __name__=='__main__':main(options,accesses)

