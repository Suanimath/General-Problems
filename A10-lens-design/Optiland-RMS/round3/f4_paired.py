"""Tighter dual lower support using the common aim equations and paired outputs.

The command f4_dual.py build must run first. All linear hulls of operations
are recomputed per ray. One target pair and one two-dimensional centroid
support are used per ray, retaining horizontal/vertical cancellation.
"""
from f4_bound import *
def build():
    s=Path('runs/f4_dual.cpp').read_text()
    def sub(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    sub('    double radius;', '''    double radius;
    int kind;
    double factor,delta,local;
    I d[K];''')
    sub('double radius=0.){','double radius=0.,int kind=0,double factor=1.){')
    sub('tape.push_back({u,v,a,b,radius});','tape.push_back({u,v,a,b,radius,kind,factor});')
    sub('        v=narrow(v,tod(q)+I(-s,s));','''        v=narrow(v,tod(q)+I(-s,s));
        if(id>=0)copy(d,d+K,tape[id].d);''')
    sub('z.d[i]=-d[i];','z.d[i]=-d[i];copy(z.d,z.d+K,tape[z.id].d);')
    sub('nextv(spread()*y.spread()));','nextv(spread()*y.spread()),1);')
    sub('(b*b*delta*delta*z.v).mag());','(b*b*delta*delta*z.v).mag(),2,(b*b*z.v).mag());')
    sub('(b*v*v).mag());','(b*v*v).mag(),3,b.mag());')
    sub('inputs[i]=z.id=record(-1);','inputs[i]=z.id=record(-1);copy(z.d,z.d+K,tape[z.id].d);')
    sub('void pull(Bound&b,const J&z,const J&fx,const J&fy,I dx,I dy){',r'''
// Write b(u)-b_initial = (X,Y) + [P;Q] u with interval coefficients.
// Mean Jacobians along the segment between the initial point and the
// actual root stay in the Cartesian box of the previous proof.
void aim_hull(const J&fx,const J&fy,I X,I Y,I invdet){
    I a=fx.d[N],b=fx.d[N+1],c=fy.d[N],d=fy.d[N+1],P[N],Q[N];
    for(int j=0;j<N;j++){
        P[j]=(b*fy.d[j]-d*fx.d[j])*invdet;
        Q[j]=(c*fx.d[j]-a*fy.d[j])*invdet;
    }
    auto delta=[&](int i){
        if(i<0)return 0.;
        auto&n=tape[i];
        if(n.delta>=0.)return n.delta;
        I x=n.d[N],y=n.d[N+1];
        double rad=(x*X+y*Y).mag();
        for(int j=0;j<N;j++){
            I z=n.d[j]+x*P[j]+y*Q[j];
            rad=nextv(rad+nextv(w[j]*z.mag()));
        }
        n.delta=rad;return rad;
    };
    for(auto&op:tape)op.delta=-1.;
    for(int j=0;j<int(tape.size());j++){
        auto&o=tape[j];o.local=o.radius;
        if(!o.kind)continue;
        double d1=delta(o.kind==3?j:o.u);
        double d2=o.kind==1?delta(o.v):d1;
        o.local=min(o.local,nextv(o.factor*nextv(d1*d2)));
    }
}
struct Pair {I x,y; double radius;};
void pull(Bound&b,const J&z,const J&fx,const J&fy,I dx,I dy,vector<Pair>&records){''')
    sub('    vector<I> adj(tape.size());','''    vector<I> adj(tape.size());
    bool second=!records.empty();int loc=0;''')
    sub('        loss=nextv(loss+nextv(adj[j].mag()*n.radius));','''        if(n.kind){
            if(second)records[loc++].y=adj[j];
            else records.push_back({adj[j],0.,n.local});
        }''')
    sub('    b.remainder=loss;','''    require(!second||loc==int(records.size()),17);
    b.remainder=loss;''')
    sub('struct Bundle {Bound x,y,r0,r9,r10;', 'struct Bundle {vector<Pair> records;Bound x,y,r0,r9,r10;')
    sub('        auto bound=[&](const J&z){','''        if(!rim)aim_hull(fx,fy,X,Y,invdet);
        auto bound=[&](const J&z){''')
    sub('pull(result,z,fx,fy,dx,dy);','pull(result,z,fx,fy,dx,dy,out.records);')
    sub('                rays.push_back(a);','                rays.push_back(move(a));')
    sub('                mx=mx+a.x.q*wt;my=my+a.y.q*wt;','                mx=mx+rays.back().x.q*wt;my=my+rays.back().y.q*wt;')
    sub('                remainder=remainder+H(vx.mag())', '''                double loss=0.;
                for(const auto&b:a.records){
                    double m=(vx*b.x+vy*b.y).mag();
                    loss=nextv(loss+nextv(m*b.radius));
                }
                remainder=remainder+H(loss)+H(vx.mag())''')
    Path('runs/f4_paired.cpp').write_text(s)
    args=['g++','-std=gnu++17','-O3','-march=native','-fPIC','-shared','-fno-fast-math','-fno-math-errno',
          '-ffp-contract=off','-frounding-math','runs/f4_paired.cpp','-lquadmath','-o','runs/f4_paired.so']
    subprocess.run(args,check=True)
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    elif sys.argv[1]=="absolute":solve(*sys.argv[2:],dual=True,paired=True,uniform=True)
    else:solve(*sys.argv[1:],dual=True,paired=True)
