/* The two extra observables are total Petzval and d-line back focus.
   Each is a plane in (v,u,y). The intersection with the cubic surface
   has a forced factor y, leaving a second-degree optical equation. */
function skewSection(ar,glass,goals,P,Z){
 const {r,add,mul,sub,div}=ar;
 const {make}=inverseFactory(ar);
 const surface=chromaticSurface(ar,glass,goals);
 function rows(y,v,u){
   const n=surface.numerator(y,v,u);
   return [sub(add(n.X,mul(P,v),y),add(1,u)),sub(n.KF,mul(y,add(Z,goals[2])))];
 }
 const a=rows(0,0,0);
 const diff=w=>w.map((x,i)=>sub(x,a[i]));
 const Y=diff(rows(1,0,0)),V=diff(rows(0,1,0)),U=diff(rows(0,0,1));
 const det=(W,Z)=>sub(mul(W[0],Z[1]),mul(W[1],Z[0]));
 const div0=det(V,U);
 function point(y){
   const R=a.map((z,i)=>add(z,mul(y,Y[i])));
   return [div(det(U,R),div0),div(det(R,V),div0)];
 }
 function reduced(y){
   const [v,u]=point(y);
   const {t,X,R,a,z,det}=surface.numerator(y,v,u);
   const b2=sub(sub(v,u),Z);
   const D=sub(mul(add(1,t),b2),mul(t,v));
   const value=div(sub(mul(D,R),mul(t,y,b2,det)),mul(a.W,z.W));
   return {v,u,t,X,a,b2,D,value};
 }
 const at=y=>reduced(y).value;
 function geometry(y,f){
   const {v,u,t,X,a,b2,D}=reduced(y);
   const p=div(u,v),q=div(1,v),x=div(X,u);
   const a2=div(mul(v,t,b2),D);
   const term=div(sub(a.R,div(mul(a.e0,t,y,b2),D)),a.d0);
   const b1=div(add(term,mul(x,sub(add(1,u),v))),mul(p,x));
   return {z:make(glass,p,q,x,y,b1,a2,f),p,q,x,y,P:div(add(sub(u,X),sub(1,y)),v)};
 }
 function coefficients(){
   let zero=at(0),b=at(-1),c=at(1);
   return [zero,div(sub(c,b),2),sub(div(add(b,c),2),zero),r(0)];
 }
 return {surface,point,at,geometry,coefficients,div0};
}
function floorRoot(n){
 if(n<0n)throw Error('imaginary');
 if(n<=1n)return n;
 let g=1n<<BigInt((n.toString(2).length+1)>>1);
 for(;;){let b=(g+n/g)>>1n;if(b>=g)return g;g=b}
}
function sectionBounds(cases,bits=224){
 const op=binaryBall(bits),{r,add,mul,sub,div,neg,fl,eq,bound,width}=op;
 const model=inverseFactory(op),U=1n<<BigInt(bits);
 const sqrt=a=>[floorRoot(a[0]*U),floorRoot(a[1]*U)+1n];
 const assert=(v,msg)=>{if(!v)throw Error(msg)};
 return cases.map(src=>{
    const z=src.z.map(r),L=src.glass.map(g=>g.map(r)),sys=model.shape(z,L);
    const [x,y]=sys.xy,[p,q]=sys.target;
    const P=add(mul(p,sub(1,x)),mul(q,sub(1,y)));
    const target=sys.target.slice(2);
    const section=skewSection(op,L,target,P,sys.Zd);
    const [a,b,c,d]=section.coefficients();
    assert(!eq(c,0)&&eq(section.at(y),0),'known quadratic');
    const h=sub(neg(div(b,c)),y);
    assert(!eq(h,y)&&eq(section.at(h),0),'other root');
    for(let k=1;k<7;k++){
        let v=div(3*k-8,7);
        assert(eq(section.at(v),add(a,mul(v,add(b,mul(v,c))))),'degree');
        assert(eq(mul(v,section.at(v)),section.surface.numerator(v,...section.point(v)).value),'remove y');
    }
    let roots=[y,h];
    const branches=roots.map((w,j)=>{
       const a=section.geometry(w,sys.f),b=model.shape(a.z,L);
       assert(eq(a.P,P)&&eq(b.Zd,sys.Zd)&&eq(section.at(w),0),'optical recovery');
       assert(target.every((k,i)=>eq(k,b.target[i+2])),'color targets');
       if(!j)assert(a.z.slice(0,6).every((h,i)=>eq(h,z[i])),'original geometry');
       let failures=[];
       if(a.z[3][1]<r('1/5')[0])failures.push('front_center');
       if(a.z[5][1]<r('1/5')[0])failures.push('rear_center');
       if(a.z[4][1]<0n)failures.push('gap');
       if(a.z[0][1]<0n)failures.push('front_tangent');
       if(a.p[0]>=0n||a.q[1]<=0n)failures.push('power_order');
       return {known:j===0,p:fl(a.p),q:fl(a.q),y:fl(w),z:a.z.map(fl),failures,
          interval:a.z.map(bound),width:Math.max(...a.z.map(width)),root:bound(w)};
    });
    return {key:src.key,Zd:fl(sys.Zd),P:fl(P),bits,quadratic:[a,b,c].map(bound),branches};
 });
}
function realRoots(coeff){
 const [a,b,c,d]=coeff;
 if(!Number.isFinite(a+b+c+d))return [];
 if(!d){
   if(!c)return b?[-a/b]:[];
   const disc=b*b-4*c*a;if(disc<0)return [];
   const s=-.5*(b+(b<0?-1:1)*Math.sqrt(disc));return !s?[-b/(2*c)]:[s/c,a/s];
 }
 const x=c/d,p=b/d-x*x/3,q=a/d-x*b/(3*d)+2*x**3/27;
 const D=(q/2)**2+(p/3)**3;
 let out=[];
 if(D>0){
   const h=Math.cbrt(-q/2-(q<0?-1:1)*Math.sqrt(D));
   out=[h-(h?p/(3*h):0)-x/3];
 }else if(p<0){
   let w=Math.sqrt(-p/3);
   let th=Math.acos(Math.max(-1,Math.min(1,-q/(2*w**3))))/3;
   out=[0,1,2].map(i=>2*w*Math.cos(th+i*2*Math.PI/3)-x/3);
 }else out=[-x/3];
 return out.map(v=>{
    for(let j=0;j<3;j++){
       let h=b+v*(2*c+v*3*d);if(!h)break;
       let step=(a+v*(b+v*(c+v*d)))/h;
       v-=step;
    }
    return v;
 });
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
const apply=new Function([pre('d5gc_conic_v8'),pre('d5gc_surface_v8'),pre('d5gc_section_v8')].join('\n')+';return sectionBounds')();
console.log(JSON.stringify(apply(read('runs/d5gc_v8_dual.json').inputs)));
