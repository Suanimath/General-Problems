/* Fixed two system powers and two BFL offsets.
   The regular locus of paraxial matches is a pencil of plane conics:
   one bidegree (2,2) relation in y and the pair (v=1/q, u=p/q).
   All optics except shape filtering support binary balls and BigInt. */
function chromaticSurface(ar,glass,target){
 const {r,add,mul,neg,sub,div,fl}=ar;
 const {make,shape}=inverseFactory(ar);
 const [F,C,df,dc]=target,[n,m]=glass.map(g=>g[1]);
 function line(j,phi,delta){
   const a=glass[0][j],b=glass[1][j],d=div(sub(a,n),sub(n,1)),e=div(sub(b,m),sub(m,1));
   const h=div(mul(n,add(1,d)),a),w=div(mul(m,add(1,e)),b);
   const l=neg(div(1,mul(m,add(1,e)))),k=div(sub(1,div(h,mul(phi,w))),e),
       c=neg(div(mul(h,d),mul(phi,w,e))),z=neg(div(delta,e));
   function row(y,v,u,X){
      const W=add(1,mul(e,y)),s=add(u,mul(d,X));
      const d0=mul(d,W),e0=mul(e,s);
      const R=add(div(mul(phi,v),mul(h,w)),neg(div(s,w)),
                 neg(div(W,h)),mul(sub(add(1,u),v),W));
      return {d0,e0,R,W};
   }
   return {l,k,c,z,d,e,h,w,row};
 }
 const b=line(0,F,df),c=line(2,C,dc);
 const A=sub(b.c,c.c),B=sub(b.k,c.k),E=sub(b.l,c.l),U=sub(b.z,c.z);
 function numerator(y,v,u){
   const X=div(sub(mul(y,sub(df,dc)),add(mul(E,v),mul(B,u),U)),A);
   const KF=add(mul(b.l,v),mul(b.k,u),mul(b.c,X),b.z);
   const psi=sub(mul(y,add(sub(v,u),df)),KF);
   const t=sub(mul(m,sub(1,y)),1);
   const D=sub(mul(add(1,t),psi),mul(t,y,v));
   const a=b.row(y,v,u,X),z=c.row(y,v,u,X);
   const R=sub(mul(a.d0,z.R),mul(z.d0,a.R)),det=sub(mul(a.d0,z.e0),mul(z.d0,a.e0));
   const raw=sub(mul(D,R),mul(psi,t,y,det));
   const value=div(raw,mul(a.W,z.W));
   return {X,KF,psi,t,D,a,z,R,det,raw,value};
 }
 function geometry(y,v,u,f){
   const s=numerator(y,v,u),{X,psi,t,D,a}=s;
   const x=div(X,u),p=div(u,v),q=div(1,v);
   const a2=div(mul(v,t,psi),D);
   const term=div(sub(a.R,div(mul(a.e0,t,y,psi),D)),a.d0);
   const b1=div(add(term,mul(x,sub(add(1,u),v))),mul(p,x));
   const z=make(glass,p,q,x,y,b1,a2,f);
   const P=div(add(sub(u,X),sub(1,y)),v);
   return {z,x,y,u,v,p,q,P,a2,b1,stationary:s};
 }
 function coeff(y){
   const q=(v,u)=>numerator(y,v,u).value;
   const c=q(0,0),p=q(1,0),m=q(-1,0),a=q(0,1),b=q(0,-1),s=q(1,1);
   const v=div(sub(p,m),2),w=div(sub(a,b),2);
   const vv=sub(div(add(p,m),2),c),ww=sub(div(add(a,b),2),c),vw=add(s,c,neg(p),neg(a));
   return [c,v,w,vv,vw,ww];
 }
 function tensor(){
   let lo=coeff(-1),mid=coeff(0),hi=coeff(1);
   return [mid,mid.map((x,i)=>div(sub(hi[i],lo[i]),2)),
      mid.map((x,i)=>sub(div(add(hi[i],lo[i]),2),x))];
 }
 function at(table,y){
    return table[0].map((m,i)=>add(m,mul(y,add(table[1][i],mul(y,table[2][i])))));
 }
 function evaluate(k,v,u){
    return add(k[0],mul(v,add(k[1],mul(k[3],v),mul(k[4],u))),mul(u,add(k[2],mul(k[5],u))));
 }
 function lineform(k,v,u,dv,du){
    const a=evaluate(k,v,u);
    const b=add(mul(dv,add(k[1],mul(2,k[3],v),mul(k[4],u))),
       mul(du,add(k[2],mul(k[4],v),mul(2,k[5],u))));
    const c=add(mul(k[3],dv,dv),mul(k[4],dv,du),mul(k[5],du,du));
    return [a,b,c];
 }
 function roots(k,v,u,dv,du,known=false){
    const [a,b,c]=lineform(k,v,u,dv,du).map(fl);
    let D=b*b-4*a*c;
    if(known)return c?[-b/c]:[];
    if(!(D>=0))return [];
    if(!c)return b?[-a/b]:[];
    const t=-.5*(b+(b<0?-1:1)*Math.sqrt(D));
    return !D?[-b/(2*c)]:[t/c,a/t];
 }
 return {A,B,E,U,numerator,geometry,coeff,tensor,at,evaluate,lineform,roots};
}
function verifySurface(entries,bits=224){
 const ar=binaryBall(bits),{r,add,mul,neg,sub,div,eq,fl,width}=ar;
 const model=inverseFactory(ar);
 const check=(ok,label)=>{if(!ok)throw Error(label)};
 return entries.map(src=>{
    const z=src.z.map(r),glass=src.glass.map(g=>g.map(r)),state=model.shape(z,glass);
    const [p,q]=state.target,[x,y]=state.xy,v=div(1,q),u=div(p,q);
    let S=chromaticSurface(ar,glass,state.target.slice(2));
    let table=S.tensor(),k=S.at(table,y),zero=S.numerator(y,v,u);
    check(eq(zero.X,mul(u,x))&&eq(zero.value,0)&&eq(S.evaluate(k,v,u),0),'reference');
    const reconstructed=S.geometry(y,v,u,state.f);
    check(reconstructed.z.slice(0,6).every((h,j)=>eq(h,z[j])),'full recovery');
    const Q=model.field(glass,state.target);
    let checks=0;
    for(let j=1;j<=9;j++){
        let h=div(2*j,17),a=div(j,7),b=div(2-j,3);
        check(eq(S.evaluate(S.at(table,h),a,b),S.numerator(h,a,b).value),'tensor elements');
        check(eq(S.evaluate(S.at(table,h),v,u),neg(mul(u,Q.at(h,false).val))),'fixed powers');
        checks+=2;
    }
    let sampled=[],W=0;
    for(let [dx,du]of [[0,1],[1,0],[1,1],[1,-1],[1,2],[2,1]]){
       let [a,b,c]=S.lineform(k,v,u,dx,du);
       const h=neg(div(b,c));check(eq(a,0)&&!eq(h,0),'conic line');
       const P=S.geometry(y,add(v,mul(dx,h)),add(u,mul(du,h)),state.f);
       const Z=model.shape(P.z,glass);
       check(Z.target.slice(2).every((a,i)=>eq(a,state.target[i+2])),'spectral recovery');
       check(eq(Z.xy[1],y),'fixed y');
       W=Math.max(W,...Z.target.slice(2).map(width));
       sampled.push({line:[dx,du],p:fl(P.p),q:fl(P.q),gapMM:fl(P.z[4])*10,
           thickness:[3,5].map(i=>fl(P.z[i])*10)});
    }
    return {key:src.key,linear:fl(S.A),bits,table:table.map(a=>a.map(fl)),checks,
          enclosure_width:W,original:true,sampled};
 });
}
function sweepSurface(src,samples=64){
 const op=real(),model=inverseFactory(op),L=src.glass,f=src.z[8]+100;
 const h=model.shape(src.z,L),y=h.xy[1],g=h.target.slice(2),v=1/h.target[1],u=v*h.target[0];
 const S=chromaticSurface(op,L,g),k=S.coeff(y);
 let start=Date.now(),stat=makeCounters(),P=pupil(3,8),out=[],valid=0,physical=0;
 for(let j=0;j<samples;j++){
    const t=j*Math.PI/samples,dx=Math.cos(t),du=Math.sin(t);
    for(let w of S.roots(k,v,u,dx,du,true)){
       const a=S.geometry(y,v+w*dx,u+w*du,f),z=a.z;
       const n=model.shape(z,L);
       let err=Math.max(...g.map((h,i)=>Math.abs(h-n.target[i+2])));
       if(!(err<1.e-8))continue;valid++;
       if(!(z[0]>0&&z[3]>=.2&&z[5]>=.2&&z[4]>=0&&a.p<0&&a.q>0))continue;
       physical++;
       let r=trace(z,L,P,f,false,null,stat);
       if(!r){stat.invalid++;continue}
       out.push({z,p:a.p,q:a.q,P:a.P,w,j,dx,du,err,score:r.loss,guard:r.slack,walk:r.walk});
    }
 }
 let ref=trace(src.z,L,P,f,false,null);
 return {key:src.key,reference:ref.loss,samples,valid,physical,stat,rows:out,ms:Date.now()-start};
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
const rays=fs.readFileSync('d5_crossfit.mjs','utf8');
const apply=new Function([pre('d5gc_conic_v8'),pre('d5gc_lift_v8'),rays.slice(rays.indexOf('function dot('),rays.indexOf('\nfunction measure(')),pre('d5gc_surface_v8')].join('\n')+';return {verifySurface,sweepSurface}')();
const rows=read('runs/d5gc_v8_dual.json').inputs;
console.log(JSON.stringify({intervals:apply.verifySurface(rows),sweeps:rows.map(d=>apply.sweepSurface(d,256))}));
