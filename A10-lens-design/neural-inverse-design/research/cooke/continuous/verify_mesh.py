"""Cross-check all 642 dense samples and test rejection of excessive claims."""
from compare import *
from math import comb
from time import perf_counter

def check_fields(d,name):
    data=read(BASE/f'data/C17/validation/{name}.json')
    ctx.prec=400
    count=len(data['rms'])
    widths=[A(0)]*3
    worst=0
    for j in range(count):
        theta=(A.pi()*j)/(9*(count-1))
        t=theta.tan()/(A.pi()/9).tan()
        w=t*2-1
        vals=[A(1),w]
        for i in range(2,len(d['G'])):vals.append(2*w*vals[-1]-vals[-2])
        f,b,g=[sum(c*v for c,v in zip(d[k],vals)) for k in ('F','B','G')]
        y=b/f
        ref=[1000*(g/f-y*y).sqrt(),A.pi()*theta.cos()*f,50*theta.tan()+y]
        for i,key in enumerate(['rms','area','centroid_y']):
            value=A(str(data[key][j]))
            must(value in ref[i],f'dense point excluded at {j}, {key}')
            widths[i]=max(widths[i],ref[i].rad())
        worst=max(worst,abs(float(ref[0])-data['rms'][j]))
    return dict(count=count,radius_max=widths,midpoint_rms_abs_error=worst)

def mesh_checks():
    from mesh import cc_weights,angular_weights,dyad,basis,lib
    mr,mu=63,105
    def unpack(row):
        return [A(int(x)).union(A(int(y)))/(1<<55) for x,y in row]
    for mode,m,w in ((0,mr,cc_weights(mr)),(1,mu,angular_weights(mu))):
        c=[(A.pi()*i/m).cos() for i in range(m+1)]
        if mode==0:c=[(x+1)/2 for x in c]
        q=unpack(w)
        for k in range(m if mode==0 else 2*m):
            val=sum(q)
            true=A(2)/(k+2) if mode==0 else (A(comb(k,k//2))/(1<<k) if k%2==0 else A(0))
            must(true in val,'independent radial/angular moments')
            q=[x*v for x,v in zip(q,c)]
    # Direct Python integer triple sum vs the three batched native transforms.
    dims=(6,5,7);lens=(11,12,10)
    v=np.random.default_rng(1819).integers(-(1<<52),1<<52,size=dims,dtype=np.int64)
    tr=[basis(n-1,m-1) for n,m in zip(dims,lens)]
    out=np.empty(lens,np.int64)
    must(lib.verify_poly(v,out,*dims,*lens,*tr)==0,'direct test')
    err=(dims[0]*dims[1]+dims[0]+2)//2
    q=1<<62
    for i,j,k in np.ndindex(lens):
        terms=sum(int(v[a,b,c])*int(tr[0][i,a])*int(tr[1][j,b])*int(tr[2][k,c])
                  for a,b,c in np.ndindex(dims))
        must(abs(int(out[i,j,k])*q**3-terms)<=err*q**3,'triple product')
    return dict(radial_moments=mr,angular_moments=2*mu,exact_integer_products=prod_int(lens))

def prod_int(lens):
    return int(np.prod(lens))
def run():
    out=FOLDER/'audit'
    guard=Guard(out)
    a,b=map(get_bounds,('reference','protected'))
    s=mesh_checks()
    fields={n:check_fields(d,n) for n,d in [('reference',a),('protected',b)]}
    guard.tick(1,2)
    bad=prove(a,b,'0.004','0.00003')
    for t in ('R','flux'):must(not bad['positive'][t]['ok'],'must reject excessive claims')
    # Direct evaluation gives a strict counterexample to each larger claim.
    ra,rb=endpoint(a,True),endpoint(b,True)
    ca,cb=endpoint(a,False),endpoint(b,False)
    upper=1-rb['rms_um']/ra['rms_um']
    axis=cb['area_mm2']/ca['area_mm2']-1
    must(upper<A('.004') and axis<A('0.00003'),'endpoint refutation')
    data=serial(dict(tests=s,fields=fields,refuted_gain_edge=upper,refuted_gain_axis=axis))
    print(data)
    save(out/'audit.json',data)
    guard.tick(2,2,True)
if __name__=='__main__':run()
