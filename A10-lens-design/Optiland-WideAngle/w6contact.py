"""Joint nominal mechanics via implicit hyper-dual ray derivatives. GPUQ only.
Independent two-sided central differences on the same light bundles verify
each column. The active-set model is still local, branch-specific and FP64.
"""
import argparse,time
from pathlib import Path
from w6gpu import cp,upload,get,read,save,NV,NZ,NC,FLAGS,ident,pulse
from w6blank import controls,adapt
from w6morse import Morse,WPN,WMD,NDIM,host,maximum,asym,sym,NUMD

def arr(x):return cp.asarray(x,dtype=cp.float64)

def worst(A,B):
    Delta=cp.abs(A-B)
    idx=cp.argmax(Delta)
    return dict(abs=host(Delta.ravel()[idx]),row=host(idx//A.shape[1]),column=host(idx%A.shape[1]),
         left=host(A.ravel()[idx]),right=host(B.ravel()[idx]),
         scaled=host(cp.max(Delta/(1.+cp.abs(B)))))

def extra():
    base=Path('w6ray.cuh').read_text()
    ev=Path('w6eval.cuh').read_text()
    ev=ev[:ev.index('KERNEL void launch(')]
    # This translation unit has no launch grid. Ntrace depends on NP and
    # RIM from the integration grid, which is compiled by Morse separately.
    ev='\n'.join(line for line in ev.splitlines()
                 if not line.startswith('constexpr int Ntrace='))+'\n'
    mat=Path('w6morse.cuh').read_text()
    idx=mat[mat.index('DEV void wmIndex'):mat.index('KERNEL void wmMixed')]
    pre=mat[:mat.index('DEV double wmStep')]
    src=base+ev+'constexpr int WPN=NZ+48;\n'+pre+idx+Path('w6contact.cuh').read_text()
    src=src.replace('ef=23.52001,fn=3.800002','ef=23.5200003,fn=3.8000001')
    return cp.RawModule(code=src,options=FLAGS+('--Ofast-compile=mid',))
class Contact(Morse):
    def __init__(self,src):
        p=src['params']
        if not(p['profile']=='fine' and src['row_max_error']<1.e-9):raise ValueError('profile')
        super().__init__('fine',tuple(p['order']),p['rim'])
        self.s=upload(src['source_lens']).reshape(1,NV)
        self.extra=extra()
        self.lens=cp.empty((WMD+1,57,4))
        self.Z('wcChart',WMD+1,self.s,self.lens)
    def Z(self,name,n,*args):
        xs=tuple(cp.int32(i) if type(i)==int else cp.float64(i) if type(i)==float else i for i in args)
        self.extra.get_function(name)(((n+63)//64,),(64,),xs)
    def differential(self,nf,na):
        k=49
        n=3*nf*(na+2)
        heights=cp.empty((n,16));bad=cp.zeros(6,cp.int32)
        for start in range(0,n,1536):
            self.Z('wcFoot',min(n-start,1536),self.s,start,min(n-start,1536),na,nf,heights,bad)
            pulse()
        if bad[0].item():raise RuntimeError(('grid',host(bad)))
        path=cp.empty((k,4));record=cp.empty((16,10))
        self.extra.get_function('wcChoose')((k,),(1,),(cp.int32(n),cp.int32(na),cp.int32(nf),heights,path,record))
        roots=cp.empty((k,6))
        self.Z('wcAim',k,self.s,self.lens,path,roots,bad)
        pulse()
        if bad[0].item():raise ValueError(('aim',host(bad)))
        out=cp.empty((WMD,k,4));err=cp.empty((WMD,k,3))
        for start in range(0,WMD,128):
            ran=min(WMD-start,128)
            self.Z('wcSolve',ran*k,self.lens,path,roots,start,ran,out,err,bad);pulse()
        if cp.any(bad>0).item():raise ValueError(('sensitivity',host(bad)))
        c=cp.empty(NC);A=cp.zeros((NC,WPN));H=cp.zeros((NC,WPN,WPN))
        self.Z('wcMechanics',WMD,self.lens,out,c,A,H,bad)
        pulse(force=True)
        err=cp.max(err.reshape(-1,3),axis=0)
        rec=dict(rays=n,fields=nf,half_azimuth=na,feet=host(record),aim_max=host(err),
              failure=host(bad),min_signed_slack=host(cp.min(c)),width=host(cp.max(record[:,0])))
        print('differentiate',nf,na,rec['aim_max'],rec['failure'],rec['min_signed_slack'],flush=True)
        if cp.any(bad>0).item() or not cp.all(err<arr([1.e-11,1.e-10,1.e-8])).item():
            raise ArithmeticError('implicit solve')
        return c,A,H,rec
    def check(self,A,active,h):
        var=cp.empty((NDIM,NV));self.K('wmProbes',(NDIM,),1,self.s,h,var)
        cn,info=self.geometry(var);C=cp.empty_like(cn);q=cp.empty_like(info)
        bad=cp.zeros(1,cp.int32);small=cp.empty_like(A);full=cp.empty_like(A)
        for p in range(0,NDIM,48):
            _,C[p:p+48],q[p:p+48]=self.evaluate(var[p:p+48])
            pulse()
        self.K('wmContacts',(WPN,),128,cn,info,h,small,bad)
        self.K('wmContacts',(WPN,),128,C,q,h,full,bad)
        pulse()
        if bad.item():raise ArithmeticError('unusable optical stencil')
        compare=dict(step=h,cardinal_to_full_value=maximum(C-cn),same_delta=worst(small,full),
              fd_vs_implicit=worst(full,A),active_fd_vs_implicit=worst(full[active],A[active]))
        print('stencil',h,compare['same_delta'],compare['fd_vs_implicit'],flush=True)
        return compare
    def refit(self,doc,c,A,H):
        s=self.s
        _,_,_,_,G,normal,fail=self.stencil(s)
        src=doc['params'];Y=upload(doc['central']['gradient'])
        lm=cp.full(1,src['eta'],cp.float64)
        steps=cp.empty((NUMD,NZ+NC+8))
        self.K('wmExact',((NZ*NC+127)//128,),128,Y,A,normal,G)
        self.K('solve',(1,NUMD),128,normal,G,c,fail,lm,steps)
        mu=cp.empty(NC);gr=cp.empty(WPN);st=cp.empty(6)
        self.K('wmMultipliers',(1,),128,steps,A,Y,mu,gr,st)
        which=cp.empty(NZ,cp.int32);ma=cp.zeros(1,cp.int32);basis=cp.empty((NZ,NZ))
        check=cp.empty(3)
        self.K('wmBasis',(1,),1,A,mu,src['dual'],which,ma,basis,check)
        pulse()
        n=ma.item()
        if not 0<n<NZ or fail.item():raise ArithmeticError(('contact set',n))
        active=which[:n];B=basis[:NZ-n].copy()
        doc['kkt']=dict(mu=get(mu),minimum_priority=src['dual'],active=host(active),slack=host(c[active]),
             correction=get(steps[0,:NZ]),step=get(st),null_check=get(check),null=host(B),
             max_geometry_gradient=maximum(gr[:NZ]),gradient=get(gr))
        doc.update(probe_diff=host(A),constraints=host(c))
        print('refit',host(active),host(st),doc['kkt']['max_geometry_gradient'],flush=True)
        return active,B,cp.sum(H*mu[:,None,None],axis=0)


def main(a):
    t=time.monotonic()
    if Path(a.out).exists():raise FileExistsError(a.out)
    raw=read(a.matrix);active=cp.asarray(raw['kkt']['active'],cp.int32)
    e=Contact(raw)
    print('start exact W',ident(),a,flush=True)
    c,A,H,small=e.differential(4,2)
    dc,B,T,large=e.differential(a.fields,a.spokes)
    mu=upload(raw['kkt']['mu'])
    old=arr(raw['contact_terms']['matrix'])
    current=cp.sum(mu[:,None,None]*H,axis=0)
    report=dict(config=vars(a),device=ident(),official=False,
           rays='height, sin(pupil), cos(pupil), field, colour, gap to runner-up, runner-up sin/cos/field/colour',
           cardinal=small,expanded=large,raw_value_error=maximum(c-upload(raw['constraints'])),
           raw_probe=worst(A,arr(raw['probe_diff'])),raw_contact=worst(current,old),
           expanded_slack_error=maximum(dc-c),expanded_first=worst(B,A),
           expanded_second=worst(cp.sum(mu[:,None,None]*T,axis=0),current),steps=[])
    print('analytic contacts',report['raw_value_error'],report['raw_contact'],report['expanded_first'],flush=True)
    save(a.out,report)
    if report['raw_value_error']>1.e-8:raise ValueError('wrong contact model')
    for h in a.steps:
        item=e.check(A,active,h)
        report['steps'].append(item)
        save(a.out,report)
    _,_,_,_,ordinary,_,bad=e.stencil(e.s)
    report.update(native_hfd=worst(ordinary[0],A[:,:NZ]),bad_native=host(bad))
    # Check at fixed multipliers, including the original production step
    # and two additional scales of the physical second-difference formula.
    report['curvatures']=[]
    for h in a.curve:
        D,err=e.curvature(e.s,mu,c,h)
        row=dict(h=h,step=maximum(err),fd=worst(D,current))
        report['curvatures'].append(row)
        print('curvature',row,flush=True)
        save(a.out,report)
    if a.expanded:c,A,H=dc,B,T
    doc={key:raw[key] for key in ('params','source_lens','glass','angles','central','row_max_error','columns','lag_margin','multiplier_fit')}
    doc.update(device=ident(),official=False,contact_check=report)
    active,N,V=e.refit(doc,c,A,H)
    optical=arr(raw['optical_matrix'])
    if a.second:
        newer=read(a.second)
        if newer['source_lens']!=doc['source_lens'] or newer['params']['grid']!=raw['params']['grid']:
            raise RuntimeError('optical comparison')
        if newer['lag_margin']<=0:raise ValueError('lag boundary')
        f=arr(newer['optical_matrix'])
        h=arr([raw['params']['step'],newer['params']['step']])
        alpha=h[1]**2/(h[0]**2-h[1]**2)
        optical=f+alpha*(f-optical)
        report['optical_asym']=asym(optical)
    M=sym(optical)-V
    doc.update(lagrangian=host(M),optical_matrix=host(optical),contact_terms=dict(
        matrix=host(V),method='implicit fixed-branch hyperdual',norm=maximum(V)))
    doc['schur']=e.projected(M,A,active,N,raw['params']['ridge'])
    report.update(wall_s=time.monotonic()-t)
    save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--matrix',default='runs/w6morse2.json')
    p.add_argument('--second')
    p.add_argument('--fields',type=int,default=61)
    p.add_argument('--spokes',type=int,default=128)
    p.add_argument('--expanded',action='store_true')
    p.add_argument('--steps',nargs='+',type=float,default=[.000012,.000004,.000001,.00000025])
    p.add_argument('--curve',nargs='*',type=float,default=[.000004,.000001])
    a=p.parse_args()
    if a.fields<2 or a.spokes<2:raise ValueError('rim')
    main(a)
