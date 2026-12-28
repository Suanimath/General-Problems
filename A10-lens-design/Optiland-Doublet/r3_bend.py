"""Separate quadrature, ray-transfer and shape curvature errors in the gap."""
from r3_bridge import *


def small(nr=3,nt=3):
    x,w=np.polynomial.legendre.leggauss(nr)
    t=(np.arange(nt)+.5)*np.pi/nt
    return np.array([[np.sqrt((1+r)*.5)*np.sin(a),np.sqrt((1+r)*.5)*np.cos(a),
                      p/(2*nt)]for r,p in zip(x,w)for a in t])


def direct(q,g,nodes):
    c,t=build(q,g)
    test=Contact(c,t,g,q[-1]);test.panels(nodes)
    x,p=test.forward(test.q)
    X,S=test.actual(x,p)
    return (X-test.s)*q[-1]*1.e3


def compare(q,i,nodes):
    g=G[i]
    a=direct(q,g,nodes)
    A=np.concatenate((a[...,None],np.stack([direct(q+v*1.j*1.e-20,g,nodes).imag*1.e20
                for v in np.pad(np.diag(SCALE),((0,0),(0,1)))],axis=-1)),axis=-1)
    def view(t):
        v=canonical(t,nodes)
        B=v.T@v
        w=normal(B)
        rm=w[0]+.006*w[2]**2
        nxt=q+np.r_[SCALE*w[3:],0.]
        _,_,_,z,_=transfer(g,nxt,small(1,1))
        u=measure(z,i,10,5,0.)
        return dict(start=w[1]/400.,predicted=rm/400.,raw=(w[0]-RIDGE*w[2])/400.,step=np.sqrt(w[2]),
            delta=w[3:].tolist(),actual=(u[0]/20.)**2,violation=u[1],next=nxt.tolist())
    _,_,M,_,_=transfer(g,q,nodes)
    ref=canonical(A,nodes)
    rel=np.linalg.norm(canonical(M-A,nodes),axis=0)/np.linalg.norm(ref,axis=0)
    return dict(actual=view(A),coupled=view(M),relative=rel.tolist())


def run():
    rows=[]
    for key in ('r3focus','r2flint00','r3split0','r2finite','r3match6_w0','r3split1'):
        q=chart(key)
        for tag in dict.fromkeys([key,'r3focus']):
            i=load(tag)[1]
            actual=chart(tag)
            if q[1]*actual[1]<0.:continue
            records={}
            for nr,nt in ((2,3),(3,3),(4,6),(16,32)):
                r=compare(q,i,small(nr,nt))
                records[str(nr)]=r
                print(key,tag,nr,'est',round(r['coupled']['predicted'],7),'pred',round(r['actual']['predicted'],7),
                       'actual',round(r['actual']['actual'],7),'step',round(r['actual']['step'],4),'err',max(r['relative']))
            rows.append(dict(key=key,target=tag,delta=((actual-q)[:7]/SCALE).tolist(),records=records))
    Path('runs/r3bend.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':run()

