"""Lift the ray operations, keep a separate dual multiplier for every node.

This bounds the nonlinear remainder using local products of perturbations,
without replacing first derivatives throughout the whole interval by
independent intervals in the final linear lower support.
"""
from f4_bound import *
def prepare():
    s=Path('f4_bound.cpp').read_text()
    def sub(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    sub('struct J {',r'''
struct Operation{
    int u,v;
    I a,b;
    double radius;
};
vector<Operation> tape;
int origin,inputs[K];
I slopes[K];
int record(int u,I a=0.,int v=-1,I b=0.,double radius=0.){
    tape.push_back({u,v,a,b,radius});
    return int(tape.size())-1;
}
struct J {
    int id=-1;
    double spread()const{return (v-tod(q)).mag();}
''')
    sub('J z;z.v=-v;z.q=-q;', 'J z;z.v=-v;z.q=-q;z.id=record(id,-1.);')
    sub('J z;z.q=q+y.q;z.v=v+y.v;', 'J z;z.q=q+y.q;z.v=v+y.v;z.id=record(id,1.,y.id,1.);')
    sub('J z;z.q=q-y.q;z.v=v-y.v;', 'J z;z.q=q-y.q;z.v=v-y.v;z.id=record(id,1.,y.id,-1.);')
    sub('J z;z.q=q*y.q;z.v=v*y.v;', '''J z;z.q=q*y.q;z.v=v*y.v;
        z.id=record(id,tod(y.q),y.id,tod(q),nextv(spread()*y.spread()));''')
    sub('I b=tod(y);J z;z.q=q*y;z.v=v*b;', 'I b=tod(y);J z;z.q=q*y;z.v=v*b;z.id=record(id,b);')
    sub('J z;z.q=q.inv();z.v=v.inv();I m=-z.v*z.v;', '''J z;z.q=q.inv();z.v=v.inv();I m=-z.v*z.v;
        I b=tod(z.q);I delta=spread();
        z.id=record(id,-b*b,-1,0.,(b*b*delta*delta*z.v).mag());''')
    sub('J z;z.q=root(x.q);z.v=root(x.v);I m=I(.5)/z.v;', '''J z;z.q=root(x.q);z.v=root(x.v);I m=I(.5)/z.v;
    I b=I(.5)/tod(z.q),v=z.spread();
    z.id=record(x.id,b,-1,0.,(b*v*v).mag());''')
    sub('J z(center);z.d[i]=tod(slope);', '''J z(center);z.d[i]=tod(slope);
    inputs[i]=z.id=record(-1);slopes[i]=tod(slope);''')
    sub('struct Bound{','struct Bound{double remainder=0.;')
    sub('struct Bundle {',r'''
void pull(Bound&b,const J&z,const J&fx,const J&fy,I dx,I dy){
    // On F=0, Z = Z - ax*F_x - ay*F_y. Any real choice of ax, ay
    // gives a lower support after retaining the residual aim derivative.
    double ax=.5*(dx.a+dx.b),ay=.5*(dy.a+dy.b);
    vector<I> adj(tape.size());
    adj[z.id]=1.;
    adj[fx.id]=adj[fx.id]-I(ax);
    adj[fy.id]=adj[fy.id]-I(ay);
    H gap=z.q-H(ax)*fx.q-H(ay)*fy.q-b.q;
    double loss=tod(gap).mag();
    for(int j=int(tape.size())-1;j>=0;j--){
        const auto&n=tape[j];
        if(n.u>=0)adj[n.u]=adj[n.u]+n.a*adj[j];
        if(n.v>=0)adj[n.v]=adj[n.v]+n.b*adj[j];
        loss=nextv(loss+nextv(adj[j].mag()*n.radius));
    }
    for(int i=0;i<N;i++)b.d[i]=adj[inputs[i]]*slopes[i];
    for(int i=N;i<K;i++)loss=nextv(loss+nextv(adj[inputs[i]].mag()*w[i]));
    b.remainder=loss;
}
struct Bundle {''')
    sub('        double ix,iy;', '        tape.resize(origin);double ix,iy;')
    sub('            return result;', '            if(!rim)pull(result,z,fx,fy,dx,dy);\n            return result;')
    sub('Camera model;model.start(p,glass);', 'tape.clear();Camera model;model.start(p,glass);origin=tape.size();')
    sub('        Bound score;', '        Bound score;H remainder=0.;')
    sub('                I vx=tod(wx*wt*H(2)),vy=tod(wy*wt*H(2));', '''                I vx=tod(wx*wt*H(2)),vy=tod(wy*wt*H(2));
                remainder=remainder+H(vx.mag())*H(a.x.remainder)+H(vy.mag())*H(a.y.remainder);''')
    sub('        H loss=0.;','        H loss=remainder;')
    sub('        return offset;', '        pair(remainder/H(625));return offset;')
    Path('runs/f4_dual.cpp').write_text(s)
    args=['g++','-std=gnu++17','-O3','-march=native','-fPIC','-shared','-fno-fast-math','-fno-math-errno',
          '-ffp-contract=off','-frounding-math','runs/f4_dual.cpp','-lquadmath','-o','runs/f4_dual.so']
    subprocess.run(args,check=True)
def solve_dual(*args):
    return solve(*args,dual=True)
if __name__=='__main__':
    if sys.argv[1]=='build':prepare()
    else:solve_dual(*sys.argv[1:])
