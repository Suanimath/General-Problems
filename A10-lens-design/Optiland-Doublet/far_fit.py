"""Constrained branch tracking followed by unconstrained release.

For front and rear stops, the original residual's last constraint is
inactive. The frozen ray tracer is reused in memory with one temporary
search inequality there. Every final objective uses the unmodified tracer.
"""
from far_chart import *
import gpu,resource
from gpu import cp,optimize
from duty import pace

def profiled_module():
    code=gpu.source
    anchor='if(!calc(x,g+i*6,p,N,s[i],it,out,nullptr,eps)){'
    assert code.count(anchor)==1
    code=code.replace(anchor,'double state[16]={};\n '+anchor.replace('nullptr','state'))
    anchor='for(int l=0;l<m;l++)out[l]=1.;\n }'
    assert code.count(anchor)==1
    # x[7] is inactive for these endpoint stops. Here it carries the
    # profile id, which is constant through the derivative stencil.
    code=code.replace(anchor,anchor+r'''else {
   int k=(int)(x[7]+.5);
   double d=-.1;
   if(k==1)d=.00035*(151.-state[4]);
   if(k==2)d=.00035*(246.-state[4]);
   if(k==3)d=.00035*(480.-state[4]);
   if(k==4)d=.0007*(8.-state[5]);
   if(k==5)d=.0007*(24.-state[5]);
   if(k==6)d=.0007*(48.-state[5]);
   if(k==7)d=.0005*(78.-state[6]);
   if(k==8)d=-fmin(state[0]*state[1],state[2]*state[3])*15.;
   if(k==9)d=-state[14]-.008;
   if(k==10)d=state[15]-.0075;
   if(k==11)d=.004*(.78-.052335956242943835*fabs(1.+state[4]*state[1]));
   if(k==12)d=.004*(.45+state[4]*state[0]*(g[i*6+1]-1.)/g[i*6+1]);
   out[m-1]=d;
 }''')
    return cp.RawModule(code=code,options=('--std=c++17',))

def run(src,key,start=0,count=None):
    assert key.startswith('far_') and src.startswith('far_')
    data=np.load('models/'+src+'.npz')
    take=slice(start,start+count if count is not None else None)
    z,i,s,b,style=[data[k][take]for k in ('z','i','s','band','style')]
    assert np.isin(s,[0,3,10,11]).all()
    print('CUDA',cp.cuda.runtime.getDeviceProperties(0)['name'],src,len(z),flush=True)
    clock=time.monotonic()
    def batch(x,j,sl,stages,batch):
        out=[]
        for k in range(0,len(x),batch):
            ix=slice(k,k+batch)
            r=optimize(x[ix],j[ix],sl[ix],stages,eps=.000015,ret=True)
            out.append(r)
            print(src,'batch',k,len(r[0]),'um',np.quantile(r[1],[0,.1,.5]),'elapsed',
                  round(time.monotonic()-clock,2),flush=True)
        return tuple(map(np.concatenate,zip(*out)))
    def select(c,b,n,r):
        order=np.argsort(c)
        return np.unique(np.concatenate([order[:n]]+[order[b[order]==mode][:r]for mode in np.unique(b)]))
    official_model=gpu.mod
    x=z.copy();x[:,7]=b
    try:
        gpu.mod=profiled_module()
        xf,cf=batch(x,i,s,[(12,.085,27),(8,.48,29)],2048)
        keep=select(cf,b,690,46)
        xf[keep],cf[keep]=batch(xf[keep],i[keep],s[keep],[(1,1.35,23)],768)
    finally:
        gpu.mod=official_model
    xf[:,7]=.5
    np.savez('models/'+key+'_bounds.npz',z=xf,i=i,s=s,c=cf,selected=keep,band=b,style=style)
    import base
    x,c=batch(xf[keep],i[keep],s[keep],[(8,.16,26),(1,1.20,30)],1024)
    final=select(c,b[keep],195,8)
    keep=keep[final]
    x,c=batch(x[final],i[keep],s[keep],[(2,3.,27),(3,7.,15)],200)
    order=np.argsort(c);keep=keep[order];x=x[order];c=c[order]
    np.savez('models/'+key+'.npz',z=x,i=i[keep],s=s[keep],c=c,origin=keep+start,band=b[keep],style=style[keep])
    report=[]
    for m in np.unique(b):
        rows=np.flatnonzero((b[keep]==m)&np.isfinite(c))
        sel=np.flatnonzero((b==m)&np.isfinite(cf))
        if not len(rows) or not len(sel):continue
        j=sel[np.argmin(cf[sel])];k=rows[0]
        v,h,w=measure(xf[j],i[j],s[j],4,.000015)
        r,t,y=measure(x[k],i[keep[k]],s[keep[k]],4,.000015)
        row=dict(group=int(m),n=len(sel),restraint_index=int(j),release_index=int(k),
             held_proxy=float(cf[j]),held_rms_um=float(v),held_violation=float(h),held_state=w.tolist(),
             released_proxy=float(c[k]),released_rms_um=float(r),released_violation=float(t),released_state=y.tolist(),
             released_glass=[names[t] for t in i[keep[k]]])
        report.append(row)
        print('group',m,'held um',round(v,7),'released um',round(r,7),'fit',row['released_glass'],flush=True)
    for k,j in enumerate(keep[:3]):save(key+'_'+str(k),x[k],i[j],s[j],5,.000015)
    saveinfo=dict(label=key,source=src,start=start,n=len(z),groups=report,
                  rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
    Path('runs/'+key+'_fit.json').write_text(json.dumps(saveinfo,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
