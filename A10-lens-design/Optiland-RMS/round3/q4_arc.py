"""Check actual feasible arcs in a continuous material relaxation.
No interpolated spectrum in this script is a candidate for submission.
"""
from q4_kkt import *
def make_arc(tag,stop=''):
    a=dict(np.load('models/'+tag+'.npz'))
    d=read('models/'+tag+'.json')
    F=CPU(d,14)
    A=a['act'];x0=a['x']
    M,R,E,RG=reduced(a)
    g=M.T@a['L']
    v0=a['spot']@a['spot']
    def arc(t,p):
        x=x0.copy();x[free]+=(M@p)*t/metric[free]
        for k in range(7):
            result=F(x,26,5)
            if result is None:return None
            Y,S=result
            errs=S[0,A]
            if np.max(abs(errs))<3.e-12:break
            C=(S[1+geoid]/metric[geoid,None]).T
            x[geoid]-=(np.linalg.pinv(C[A])@errs)/metric[geoid]
        dr=x[free]-x0[free]
        return dict(t=float(t),value=float(Y[0]@Y[0]),max_err=float(np.max(abs(errs))),
             slack=float(np.min(np.delete(S[0],A))),correction=float(np.linalg.norm(metric[free]*dr-t*(M@p))))
    data={}
    for key in ['all','rear4','front2','last3','rear4_index','rear4_dispersion','front2_dispersion']:
        n={'all':list(range(6)),'rear4':list(range(2,6)),'front2':[0,1],'last3':[3,4,5]}[key.split('_')[0]if key!='all' else 'all']
        ind=[j*3+k for j in n for k in range(3)if ((k>0) if key.endswith('dispersion')else ((k==0) if key.endswith('index')else True))]
        U=np.eye(18)[:,ind]
        V=U@null_space((g@U)[None,:])
        v,w=np.linalg.eigh(V.T@R@V);p=V@w[:,0]
        gn=p@RG@p
        print(tag,key,'kkt,gn',v[0],gn,'slope',g@p,'|M|',np.linalg.norm(M@p))
        path=[]
        for t in [.03,.01,.003,.001,.0003,.0001]:
            l,r=arc(-t,p),arc(t,p)
            if l is None or r is None:continue
            sym=(l['value']+r['value']-2*v0)/t**2
            print(t,'avg d2',round(sym,7),'error',round(sym-v[0],8),'slack',round(min(l['slack'],r['slack']),8))
            path.append(dict(minus=l,plus=r,d2=float(sym)))
        data[key]=dict(ind=ind,kkt_modes=v.tolist(),gn_same_direction=float(gn),direction=p.tolist(),
                       slope=float(g@p),geometry_direction=(M[:23]@p).tolist(),path=path)
    save('runs/'+tag+'_arc.json',dict(origin=tag,hash=sha('models/'+tag+'.npz'),base=float(v0),
        slope=g.tolist(),shape_min=float(E[0]),data=data))
if __name__=='__main__':
    for tag in sys.argv[1:]:make_arc(tag)
