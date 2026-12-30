/* Independently eliminate four color targets by interpolation and exact
   decimal fractions. No polynomial kernel or original Cramer solve.
   The same factories work with binary64 for small geometric probes. */
function rational(){
 function gcd(a,b){if(a<0n)a=-a;if(b<0n)b=-b;while(b){const r=a%b;a=b;b=r}return a}
 function normalize(n,d){
    if(d===0n)throw Error('zero denominator');
    if(d<0n){n=-n;d=-d}
    const g=gcd(n,d);return [n/g,d/g];
 }
 function r(x){
    if(Array.isArray(x))return x;
    let v=String(x);
    if(v.includes('/')){let [n,d]=v.split('/').map(BigInt);return normalize(n,d)}
    let [m,p='0']=v.toLowerCase().split('e'),[a,b='']=m.split('.');
    let d=b.length-Number(p),n=BigInt(a+b);
    return d>=0?normalize(n,10n**BigInt(d)):normalize(n*10n**BigInt(-d),1n);
 }
 function plus(a,b){let [n,d]=r(a),[m,t]=r(b);return normalize(n*t+m*d,d*t)}
 function times(a,b){let [n,d]=r(a),[m,t]=r(b);return normalize(n*m,d*t)}
 function neg(a){let [n,d]=r(a);return [-n,d]}
 function sub(a,b){return plus(a,neg(b))}
 function div(a,b){let [n,d]=r(a),[m,t]=r(b);return normalize(n*t,m*d)}
 function fl(a){
    let [n,d]=r(a),sg=n<0n?-1:1;if(n===0n)return 0;
    let x=String(sg<0?-n:n),y=String(d);
    return sg*Number(x.slice(0,16))/Number(y.slice(0,16))*10**(Math.max(0,x.length-16)-Math.max(0,y.length-16));
 }
 return {r,add:(...a)=>a.reduce(plus,0),mul:(...a)=>a.reduce(times,1),neg,sub,div,fl,
    eq:(a,b)=>sub(a,b)[0]===0n,str:a=>r(a).join('/')};
}
function real(){
 return {r:Number,add:(...a)=>a.reduce((u,v)=>u+v,0),mul:(...a)=>a.reduce((u,v)=>u*v,1),
    neg:a=>-a,sub:(a,b)=>a-b,div:(a,b)=>a/b,fl:x=>x,eq:(a,b)=>a===b,str:String};
}
function inverseFactory(ar){
 const {r,add,mul,neg,sub,div,fl,eq}=ar;
 function shape(z,glass){
   const f=add(z[8],100),[n,m]=glass.map(g=>g[1]);
   const c=z.slice(0,3).map(t=>div(mul(t,f),100));
   const [T,g,W]=z.slice(3,6).map(t=>div(mul(t,10),f));
   function one(c1,c2,t,n){
      let a=mul(c1,sub(n,1)),b=mul(c2,sub(1,n)),e=div(t,n);
      let A=sub(1,mul(e,a)),D=sub(1,mul(e,b)),p=add(a,b,neg(mul(e,a,b)));
      let s=eq(p,0)?null:sub(1,div(add(a,b),mul(n,p)));
      return {p,s,A,D,B:e};
   }
   let front=one(c[0],c[1],T,n),R=one(c[2],0,W,m);
   let h=sub(front.A,mul(g,front.p));
   let a=sub(mul(R.A,h),mul(R.B,front.p));
   c[3]=div(sub(sub(1,front.p),mul(R.p,h)),mul(sub(1,m),a));
   const rear=one(c[2],c[3],W,m);
   function image(j){
     let l=one(c[0],c[1],T,glass[0][j]),b=one(c[2],c[3],W,glass[1][j]);
     let mid=sub(l.A,mul(g,l.p)),phi=add(mul(b.p,mid),mul(b.D,l.p));
     return [phi,div(sub(mul(b.A,mid),mul(b.B,l.p)),phi)];
   }
   let [F,df]=image(0),[p0,d]=image(1),[C,dc]=image(2);
   return {target:[front.p,rear.p,F,C,sub(df,d),sub(dc,d)],p0,f,c,
      xy:[front.s,rear.s],Zd:d};
 }
 function field(glass,spec){
    const [p,q,F,C,df,dc]=spec,n=glass[0][1],m=glass[1][1];
    const H=div(sub(add(p,q),1),mul(p,q)),l0=div(sub(1,p),q);
    function line(k,power,delta){
      let a=glass[0][k],b=glass[1][k],d=div(sub(a,n),sub(n,1)),e=div(sub(b,m),sub(m,1));
      let u=div(mul(n,add(1,d)),a),v=div(mul(m,add(1,e)),b);
      let L=div(sub(1,div(mul(p,u),power)),mul(q,v));
      let k0=div(sub(sub(L,l0),delta),e),k1=neg(div(mul(p,u,d),mul(power,q,v,e)));
      function row(x,y){
        const U=add(1,mul(x,d)),W=add(1,mul(y,e));
        let rr=add(mul(H,U,W),neg(div(U,mul(q,v))),neg(div(W,mul(p,u))),div(power,mul(p,q,u,v)));
        return {c:mul(d,W),e:mul(e,U),R:rr,W};
      }
      return {k0,k1,row};
    }
    let l=line(0,F,df),b=line(2,C,dc);
    let alpha=sub(l.k1,b.k1),beta=sub(df,dc),rhs=sub(b.k0,l.k0);
    function coordinate(w,freeX){
      return freeX?[w,div(sub(mul(alpha,w),rhs),beta)]:[div(add(rhs,mul(beta,w)),alpha),w];
    }
    function at(w,freeX){
      let [x,y]=coordinate(w,freeX);
      let psi=sub(mul(y,add(l0,df)),add(l.k0,mul(l.k1,x)));
      let psiC=sub(mul(y,add(l0,dc)),add(b.k0,mul(b.k1,x)));
      let a=l.row(x,y),c=b.row(x,y);
      let det=sub(mul(a.c,c.e),mul(c.c,a.e)),N=sub(mul(a.c,c.R),mul(c.c,a.R));
      const t=sub(mul(m,sub(1,y)),1),D=sub(mul(q,add(1,t),psi),mul(t,y));
      const num=sub(mul(t,y,psi,det),mul(N,D)),val=div(num,mul(a.W,c.W));
      return {x,y,psi,psiC,a,c,t,D,det,N,num,val};
    }
    function geometry(w,freeX,f){
      const loc=at(w,freeX),{x,y,psi,a,t,D}=loc;
      let b2=div(psi,y),a2=div(mul(t,psi),D);
      let b1=div(sub(a.R,mul(a.e,y,a2)),mul(x,a.c)),t1=sub(mul(n,sub(1,x)),1);
      let a1=div(mul(t1,b1),sub(mul(p,add(1,t1),b1),t1));
      let tL=sub(add(a1,b1),mul(p,a1,b1)),tR=sub(add(a2,b2),mul(q,a2,b2));
      const h=sub(sub(H,b1),a2);
      let s1=div(mul(100,p,b1),mul(f,tL,sub(n,1))),s2=div(mul(100,p,a1),mul(f,tL,sub(1,n)));
      let s3=div(mul(100,q,b2),mul(f,tR,sub(m,1)));
      let z=[s1,s2,s3,div(mul(f,n,tL),10),div(mul(f,h),10),div(mul(f,m,tR),10),r(0),r(.5),sub(f,100)];
      return {...loc,z};
    }
    // This test uses three values, independent of the polynomial identities
    // in d5gc_quadratic.py. No derivative of the original ray tracer enters.
    function coeff(freeX){
       let zero=at(0,freeX).val,pos=at(1,freeX).val,neg=at(-1,freeX).val;
       return [zero,div(sub(pos,neg),2),sub(div(add(pos,neg),2),zero)];
    }
    function roots(freeX){
       let [c,b,a]=coeff(freeX).map(fl),disc=b*b-4*a*c;
       if(!(disc>=0))return [];
       if(!a)return b?[-c/b]:[];
       let w=-.5*(b+(b<0?-1:1)*Math.sqrt(disc));
       return disc===0?[-b/(2*a)]:[w/a,c/w];
    }
    return {at,geometry,alpha,beta,rhs,coeff,roots,preferX:Math.abs(fl(alpha))<Math.abs(fl(beta))};
 }
 function make(glass,p,q,x,y,b1,a2,f){
   const [n,m]=glass.map(a=>a[1]);
   function lens(n,p,x,k){
      let t=sub(mul(n,sub(1,x)),1),d=sub(mul(p,k,add(1,t)),t);
      let h=div(mul(t,k),d),tau=div(mul(p,k,k),d);
      return {k,h,tau};
   }
   const a=lens(n,p,x,b1),b=lens(m,q,y,a2);
   const g=sub(sub(div(sub(add(p,q),1),mul(p,q)),b1),a2);
   return [div(mul(p,b1,100),mul(f,sub(n,1),a.tau)),div(mul(p,a.h,100),mul(f,sub(1,n),a.tau)),
      div(mul(q,b.h,100),mul(f,sub(m,1),b.tau)),div(mul(f,n,a.tau),10),div(mul(f,g),10),
      div(mul(f,m,b.tau),10),r(0),r(.5),sub(f,100)];
 }
 return {shape,field,make};
}
function exactV8(entries){
 const q=rational(),{r,mul,add,sub,div,neg,fl,eq,str}=q,{shape,field,make}=inverseFactory(q);
 const insist=(good,l)=>{if(!good)throw Error(l)};
 let samples=entries.map(d=>({...d,glass:d.glass.map(a=>a.map(r)),z:d.z.map(r)}));
 function material(n,V,P){return [add(n,div(mul(sub(n,1),sub(1,P)),V)),n,sub(n,div(mul(sub(n,1),P),V))]}
 for(let [n,m,x,y]of [['3/2','3/2','7/50','21/100'],['8/5','3/2','7/50','21/100'],['31/20','31/20','4/25','6/25']]){
   let glass=[material(r(n),40,r('1/4')),material(r(m),60,r('1/4'))];
   let z=make(glass,-2,3,r(x),r(y),r('-1/12'),r('7/100'),101);
   samples.push({key:'dependent'+samples.length,glass,z,dependent:true});
 }
 return samples.map(({key,glass,z,dependent})=>{
   let start=Date.now(),c=shape(z,glass);
   insist(eq(c.p0,1),'unit d');
   let k=field(glass,c.target),branches=[],other;
   const [x,y]=c.xy;
   function diag(a,t){
     let [A,n,C]=a,P=div(sub(n,C),sub(A,C)),V=div(sub(n,1),sub(A,C));
     return {V,J:add(P,div(mul(t,P,sub(1,P)),V))};
   }
   let j1=diag(glass[0],x),j2=diag(glass[1],y);
   for(let free of [true,false]){
     let origin=free?x:y;
     let [a,b,d]=k.coeff(free);
     insist(!eq(d,0),'degree2');
     let alt=sub(neg(div(b,d)),origin);
     const verify=w=>insist(eq(k.at(w,free).val,add(a,mul(b,w),mul(d,w,w))),'interpolate');
     [origin,alt,r('4/7'),r('-9/8'),r('14/5')].forEach(verify);
     let g=k.geometry(origin,free,c.f);
     insist(eq(g.psi,g.psiC),'color equation');
     insist(eq(g.det,div(sub(j1.J,j2.J),mul(j1.V,j2.V))),'spectral factor');
     insist(eq(g.det,0)===!!dependent,'power determinant');
     insist(eq(g.val,0)&&g.z.slice(0,6).every((v,i)=>eq(v,z[i])),'forward exact');
     let h=k.geometry(alt,free,c.f),hc=shape(h.z,glass);
     insist(eq(h.val,0)&&eq(h.psi,h.psiC),'second root');
     insist(hc.target.every((v,i)=>eq(v,c.target[i])),'second closure');
     if(other)insist(other.every((v,i)=>eq(v,h.z[i])),'dual chart');
     else other=h.z;
     let bn=[a,b,d].map(fl),scale=Math.max(...bn.map(Math.abs));
     branches.push({variable:free?'x':'y',normal:bn.map(v=>v/scale),origin:fl(origin),other:fl(alt)});
   }
   return {key,exact_decimal:true,known_root:true,alternative_root:true,two_charts_agree:true,
      dependent:!!dependent,determinant:fl(k.at(x,true).det),
      alpha:fl(k.alpha),beta:fl(k.beta),xy:c.xy.map(fl),targets:c.target.map(fl),branches,
      alternate:other.map(fl),valid_thickness:[3,5].map(i=>sub(other[i],r('1/5'))[0]>=0n),
      nonnegative_gap:other[4][0]>=0n,front_tangent:other[0][0]>=0n,
      runtime_ms:Date.now()-start};
 });
}
function binaryBall(bits=224){
 const U=1n<<BigInt(bits),q=rational();
 function floor(n,d){if(d<0n)return floor(-n,-d);if(d===0n)throw Error('zero interval divisor');let p=n/d;return n<0n&&n%d!==0n?p-1n:p}
 const ceil=(n,d)=>-floor(-n,d);
 const min=(x,y)=>x<y?x:y,max=(x,y)=>x>y?x:y;
 const r=x=>{if(Array.isArray(x))return x;let [n,d]=q.r(x);return [floor(n*U,d),ceil(n*U,d)]};
 const plus=(a,b)=>[a[0]+b[0],a[1]+b[1]],neg=a=>[-r(a)[1],-r(a)[0]];
 function times(a,b){let v=[a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]];return [floor(v.reduce(min),U),ceil(v.reduce(max),U)]}
 function div(x,y){let a=r(x),b=r(y);if(b[0]<=0n&&b[1]>=0n)throw Error('denominator straddles zero');
    let v=[[0,0],[0,1],[1,0],[1,1]];return [v.map(([i,j])=>floor(a[i]*U,b[j])).reduce(min),v.map(([i,j])=>ceil(a[i]*U,b[j])).reduce(max)]}
 const sub=(a,b)=>plus(r(a),neg(b));
 const eq=(a,b)=>{let x=sub(a,b);return x[0]<=0n&&x[1]>=0n};
 const fl=a=>Number(r(a)[0]+r(a)[1])/Number(2n*U);
 return {r,neg,sub,div,eq,fl,add:(...a)=>a.map(r).reduce(plus,r(0)),mul:(...a)=>a.map(r).reduce(times,r(1)),
   bound:a=>r(a).map(String),width:a=>Number(r(a)[1]-r(a)[0])/Number(U)};
}
function anchorBounds(entries,bits=224){
 const op=binaryBall(bits),{r,eq,mul,fl,div,neg,sub,add,bound,width}=op;
 const insist=(good,l)=>{if(!good)throw Error(l)};
 const {shape,field}=inverseFactory(op);
 const rows=entries.map(d=>{
   const z=d.z.map(r),glass=d.glass.map(a=>a.map(r));
   const t=shape(z,glass),b=field(glass,t.target);
   insist(eq(t.p0,1),'unit power');
   const branch=[];let previous;
   for(let free of [true,false]){
     let known=t.xy[free?0:1],w=b.at(known,free);
     let [u,v,l]=b.coeff(free);
     insist(!eq(l,0)&&eq(w.val,0),'quadratic leading term');
     let other=sub(neg(div(v,l)),known);
     insist(!eq(other,known)&&!eq(w.det,0),'separated roots');
     let m=b.geometry(other,free,t.f);
     let check=shape(m.z,glass);
     insist(eq(m.val,0)&&eq(m.psi,m.psiC),'alternate values');
     insist(check.target.every((v,i)=>eq(v,t.target[i])),'observation check');
     insist(m.z[5][1]<0n,'second thickness unexpectedly positive');
     if(previous)insist(previous.every((v,i)=>eq(v,m.z[i])),'chart consistency');
     previous=m.z;
     branch.push({free:free?'x':'y',origin:bound(known),other:bound(other),leading:bound(l),
       alternate:m.z.map(bound),actual_thickness_mm:[3,5].map(i=>10*fl(m.z[i])),
       other_t2_mm:bound(mul(m.z[5],10)),alternate_error_width:Math.max(...m.z.map(width))});
   }
   return {key:d.key,disjoint:true,negative_t2:true,chart_consistent:true,xy:t.xy.map(fl),branch};
 });
 return {bits,denominator:String(1n<<BigInt(bits)),rows};
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const examples=['r3fit90172','r3fit90103','d5_bestApex'].map(key=>{
 const g=read('models/'+key+'.report.json').geometry.elements;
 return {key,z:read('models/'+key+'.json').z,glass:g.map(a=>a.refractive_indices_FdC)};
});
console.log(JSON.stringify({controlled:anchorBounds(examples),synthetic:exactV8([])}));
