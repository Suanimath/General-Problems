// First-order structural candidates. Run with node w5_turn.mjs.
// These values do not use the competition MTF and are never eligible scores.
import fs from 'node:fs';
function inputs(){
 const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
 const glass=read("glass.json"),excluded=read('excluded.json');
 const ab=read("runs/bulk_power.json").known,anchor=read("models/s4ash.json"),ids=anchor.ids;
 const wg=Object.fromEntries(Object.entries(glass).filter(([k])=>!(k in excluded)&&ab[k]));
 let N=ids.slice(4,7).map(k=>wg[k][1]);
 return {wg,ab,ids,N,fix:anchor.physical,grey:wg[ids[2]][1],select:Object.values(wg).map(g=>g[1])};
}
// First-order inverse on E5--E7. Units mm and 1/mm.
// L=(y,n*theta) and M=[A,B,C,D] in row-major order.
function trans(M,h){let [a,b,c,d]=M;return [a+h*c,b+h*d,c,d]}
function bend(M,p){let [a,b,c,d]=M;return [a,b,c-p*a,d-p*b]}
function rear(x,n,lo=8,hi=13){
 let M=[1,0,0,1],P=0;
 for(let j=lo;j<=hi;j++){
    let u=n[(j>>1)-4],p=(j&1?-1:1)*x[j]*(u-1);
    P+=p/u;M=bend(M,p);
    if(j<hi)M=trans(M,x[16+j]/(j&1?1:u));
 }
 return {M,P};
}
function left(M,h){let [a,b,c,d]=M;return [a,b+h*a,c,d+h*c]}
function inverse(fix,orig,gap1,t5,gap2,t6,gap3,t7,n,c9,c10,offset=0.,force=0){
 const D=fix[23]-gap1;
 let E=fix[23]+fix[24]+fix[25]+fix[26]+fix[27]+fix[28]+fix[29]-gap1-t5-gap2-t6-gap3-t7;
 let [A,B,C,H]=trans(left(orig.M,D),fix[29]-E);
 const [l,m,r]=n,U=t5/l,V=t6/m,W=t7/r,a=gap2,h=gap3;
 let p9=-(l-1)*c9,p10=(m-1)*c10;
 const [K,b,z,d]=trans(bend(trans(bend([1,U,0,1],p9),a),p10),V);
 if(!(B>0&&b>0&&h>0&&E>0))return {roots:[],area:false};
 let p8=K/b-A/B,q8=h/b+W/B;
 let p11=d/b+1/h,q11=1/(h*b);
 let p12=1/h+1/W,q12=b/h+B/W;
 let p13=1/W-H/B,q13=1/(B*W);
 let p0=(p8+p9)/l+(p10+p11)/m+(p12+p13)/r;
 let X=q11/m+q13/r,Y=q8/l+q12/r,top=p0-2*Math.sqrt(X*Y);
 let u0=orig.P+offset,disc=(p0-u0)*(p0-u0)-4*X*Y;
 let y0=Math.sqrt(Y/X),roots=[];
 let eligible=disc>=0&&p0>u0;
 const vs=force?[force]:(eligible?[2*Y/(p0-u0+Math.sqrt(disc)),(p0-u0+Math.sqrt(disc))/(2*X)]:[]);
 for(let y of vs){
    let c8=(p8-q8/y)/(l-1),c11=-(p11-q11*y)/(m-1),c12=(p12-q12/y)/(r-1),c13=-(p13-q13*y)/(r-1);
    roots.push({y,c:[c8,c9,c10,c11,c12,c13],g:[gap1,t5,gap2,t6,gap3,t7,E],n});
 }
 return {roots,y0,top,deficit:u0-top,eligible,area:true,formula:[p0,X,Y],end:E};
}
function check(x,n,R=[6.60968613567,7.49354461325,8.99640371191],guard=0.){
 const h=[5.54678282,...R,9.01460375],e=Array(7);
 let cap=0;
 function s(c,r){
   let v=1-(c*r)**2;
   return v>0?r*r*c/(1+Math.sqrt(v)):NaN;
 }
 for(let j=7;j<=13;j++){
   let r=Math.min(h[(j>>1)-3],h[((j+1)>>1)-3]);
   cap=Math.max(cap,Math.abs(x[j]*h[(j>>1)-3]));
   e[j-7]=x[16+j] + s(x[j+1],r)-s(x[j],r) -(j%2?0:1);
 }
 return {cap,e,slack:Math.min(...e),passed:cap<1.&&Math.min(...e)>guard};
}
function set(fix,t){
 let u=fix.slice();u.splice(8,6,...t.c);u.splice(23,7,...t.g);return u;
}
function confirm(fix,q,orig){
 let u=set(fix,q),s=rear(u,q.n);
 let v=trans(left(s.M,u[23]-fix[23]),u[29]-fix[29]);
 let err=Math.max(...v.map((v,i)=>Math.abs(v-orig.M[i])));
 return {err,delta:s.P-orig.P}
}
function gen(seed) {
  let i=seed;
  function u(){i=(Math.imul(1664525,i)+1013904223)>>>0;return (i+.5)/4294967296}
  return u;
}
function chart(data,n,seed,num=25000,regime=0){
 let rng=gen(seed);let {fix,N,select}=data;
 let orig=rear(fix,N),reached=0,real=0,capped=0,passed=0,top=[],best=-1e9,roots=0;
 let err=0,primary=0;const rad=[6.60968613567,7.49354461325,8.99640371191];
 const pick=()=>select[Math.floor(select.length*rng())];
 for(let i=0;i<num;i++) {
   let m=n[1]||pick(),r=n[2]||pick(),k=[n[0],m,r];
   let l=.00035+1.2*rng()**3,t=2.00006+1.5*rng()**3,a=.00035+2.9*rng()**2,v=2.00006+4.4*rng()**1.4;
   let h=.15+8*rng(),w=2.00006+3.2*rng()**1.8;
   let c9=regime==0?-.085+.226*rng():.018+.128*rng();
   let c10=rng()<.75?c9-a*.018+(rng()-.35)*.04:(rng()-.5)*.25;
   if(a+v+w+t+l+h>17.91||Math.abs(c10)>.1334)continue;
   let p=inverse(fix,orig,l,t,a,v,h,w,k,c9,c10);
   if(!p.area)continue;
   reached++;if(!p.eligible)continue;
   real++;
   for(let q of p.roots){
     roots++;let y=set(fix,q),r0=check(y,k,rad);
     if(!(r0.cap<1))continue;
     capped++;
     if(r0.slack>best)best=r0.slack;
     if(!r0.passed)continue;
     let v=confirm(fix,q,orig);if(v.err>1e-9||Math.abs(v.delta)>1e-9)throw Error('inversion');
     err=Math.max(err,v.err);primary=Math.max(primary,Math.abs(v.delta));
     passed++;top.push({...q,slack:r0.slack,cap:r0.cap});
   }
 }
 top.sort((a,b)=>b.slack-a.slack);
 return {n,seed,num,regime,reached,real,roots,capped,passed,best,err,primary,top};
}
// Standalone diagnostic for a single physical E3 / E4 contact.
// Store the geometrical lengths, NOT monochrome transmission weights, per ray.
// Pupil is specified on the actual marked surface in stop coordinates.
function system(a,ns,th,w,bounds) {
 const c=[],t=[],n=[],plate=[],sn=Math.sin(th*Math.PI/180),co=Math.cos(th*Math.PI/180);
 let A=1,B=0,C=0,D=1,U=1,X=0,m=1,a0,b0;
 for(let k=0;k<16;k++) {
   if(k===5){if(a[k]!==a[6]||a[k+16]!==0)throw Error('missing joint');continue}
   const j=c.length,h=k%2===0?k>>1:-1,g=h<0?1:ns[h][1],p=a[k]*(g-m);
   c.push(a[k]);t.push(a[16+k]);n.push(h<0?1:ns[h][w]);plate.push(h);
   C-=p*A; D-=p*B;
   if(j===5){a0=A;b0=B}
   if(j>=5){U-=p*X; X+=U*t[j]/g}
   A+=C*t[j]/g;B+=D*t[j]/g;m=g;
 }
 const xp=-X/U,ef=-1/C;
 const trace=(u,v,r)=>{
   const dstx=a[32]*u,dsty=a[32]*v;
   let x0=dstx/a0,y0=(dsty-b0*sn/co)/a0;
   for(let rep=0;rep<13;rep++) {
     let x=x0,y=y0,z=0,i=0,j=sn,k=co,op=sn*y0,one=1;
     let hx=1,hy=0,hz=0,ix=0,iy=0,iz=0,bx=0,by=1,bz=0,ux=0,uy=0,uz=0;
     let ok=true;
     for(let q=0;q<c.length;q++) {
       const f=c[q],aa=z-0.5*f*(x*x+y*y+z*z),bb=k-f*(i*x+j*y+k*z);
       const root=Math.sqrt(bb*bb+2*f*aa);
       let L=bb>0?-2*aa/(bb+root):(bb-root)/f;
       x+=L*i;y+=L*j;z+=L*k;op+=one*L;
       if(q>0 && plate[q-1]>=0)r[5+plate[q-1]]=L;
       const nx=-f*x,ny=-f*y,nz=1-f*z,ca=nx*i+ny*j+nz*k,e=one/n[q],ct=Math.sqrt(1-e*e*(1-ca*ca)),g=ct-e*ca;
       const I=e*i+g*nx,J=e*j+g*ny,K=e*k+g*nz;
       if(!(ca>0 && ct>0 && K>0 && (q===0 || L>=0)))throw Error('bad ray '+[th,w,u,v,q,ca,ct,K,L]);
       if(q<=5) {
         hx+=L*ix;hy+=L*iy;hz+=L*iz;
         bx+=L*ux;by+=L*uy;bz+=L*uz;
         const l1=(hx*nx+hy*ny+hz*nz)/ca,l2=(bx*nx+by*ny+bz*nz)/ca;
         hx-=i*l1;hy-=j*l1;hz-=k*l1;bx-=i*l2;by-=j*l2;bz-=k*l2;
         if(q===5) {
           const ex=dstx-x,ey=dsty-y;
           if(ex*ex+ey*ey>4e-25) {
             const det=hx*by-bx*hy;
             x0+=(by*ex-bx*ey)/det;y0+=(hx*ey-hy*ex)/det;
             ok=false;break;
           }
         }
         ix=e*ix-g*f*hx;iy=e*iy-g*f*hy;iz=e*iz-g*f*hz;
         ux=e*ux-g*f*bx;uy=e*uy-g*f*by;uz=e*uz-g*f*bz;
         const m1=(I*ix+J*iy+K*iz)/ct,m2=(I*ux+J*uy+K*uz)/ct;
         ix-=nx*m1;iy-=ny*m1;iz-=nz*m1;ux-=nx*m2;uy-=ny*m2;uz-=nz*m2;
       }
       if(bounds&&q>=7){
          let l=(q+1)>>1;bounds[l]=Math.max(bounds[l],Math.sqrt(x*x+y*y));
       }
       i=I;j=J;k=K;z-=t[q];one=n[q];
     }
     if(!ok)continue;
     const last=-z/k;
     r[0]=x+i*last;r[1]=y+j*last;r[2]=i;r[3]=j;r[4]=op+last;return r;
   }
   throw Error('aim');
 };
 const ray=(x,y)=>trace(x,y,new Float64Array(13));
 const chief=ray(0,0),width=[ray(0,1)[3]-ray(0,-1)[3],ray(1,0)[2]-ray(-1,0)[2]];
 const R=Math.hypot(xp,chief[1]),wl=[.0004861327,.0005875618,.0006562725][w];
 function phase(r) {
   const x=r[0]-chief[0],y=r[1]-chief[1],h=x*r[2]+y*r[3],k=(x*x+y*y-h*h)/R;
   return 2*Math.PI*(r[4]-chief[4]-h+k/(1+Math.sqrt(1-k/R)))/wl;
 }
 return {trace,ray,phase,ef,xp,chief,width,wl};
}

function finite(a,ns,al,num=4){
  const rr=[0,0,0,0,0,0,0,0];
  let samples=0,spread=0,flux=1,dist=0,front=0,off=0;let A=0,B=0,C=0,H=0,T=0;
  for(let field of [0,10,20,30]){
    const v=[];
    for(let w=0;w<3;w++){
      const s=system(a,ns,field,w,rr);
      const axis=s.chief;let t=0,ws=0;
      if(w==1&&field)dist=Math.max(dist,Math.abs(axis[1]/(s.ef*Math.tan(field*Math.PI/180))-1));
      for(let i=0;i<2;i++){
        let r=i===0?.48:1.;
        for(let j=0;j<=num;j++){
           let ang=j*Math.PI/num,l=s.ray(r*Math.sin(ang),r*Math.cos(ang));
           let ob=0;
           for(let k=0;k<8;k++)ob+=l[5+k]*al[k][w];
           let wt=(j===0||j===num?.5:1)*(i===0?2:1);
           let uz=Math.sqrt(1-l[2]**2-l[3]**2);
           v.push([l[0],l[1],l[2]/uz,l[3]/uz,wt]);samples++;
           t+=wt*Math.exp(-ob);ws+=wt;
        }
      }
      flux=Math.min(flux,t/ws);
    }
    let m=0,Y=0,L=0;
    for(let r of v){m+=r[4];Y+=r[1]*r[4];L+=r[3]*r[4]}
    Y/=m;L/=m;
    for(let [x,y,i,j,w]of v){
       y-=Y;j-=L;
       A+=w*(x*x+y*y);B+=w*(x*i+y*j);C+=w*(i*i+j*j);T+=w;
    }
  }
  let r=rr.slice(4,7).map(q=>q*1.000009+.000102);
  let ack=check(a,null,r);
  return {samples,r,clearance:ack.slack,cap:ack.cap,dist,bulk:flux,geoUm:1000*Math.sqrt(A/T),
     optUm:1000*Math.sqrt(Math.max(0,(A-B*B/C)/T)),common:-B/C,
     preliminary:ack.passed&&dist<.02&&rr[7]<9.014604};
}
function pilot(data,seed=606,num=100000,variant=0,mode=0) {
 const {fix,N,wg,ab,ids,grey}=data;
 const M0=rear(fix,N);
 const map=new Map(Object.keys(wg).filter(k=>ab[k]).map(k=>[wg[k][1],k]));
 for (let k of ids)map.set(wg[k][1],k);
 let pick=[variant==2?N[0]:grey, ...(!variant?N.slice(1):[0,0])];
 let ans=chart(data,pick,seed,num,mode);
 let cases=ans.top,mechanical=ans.passed,ok=0,passed=0,near=0,errors={},accepted=[],finitePool=[];
 for(let p of cases){
   let keys=ids.slice();
   if(variant!=2)keys[4]=ids[2];
   if(variant)for(let j=1;j<=2;j++)keys[4+j]=map.get(p.n[j]);
   if(!keys.every(k=>ab[k]))continue;
   let X=set(fix,p);
   const ns=keys.map(k=>wg[k]),al=keys.map(k=>ab[k]);
   let z;
   try{z=finite(X,ns,al,4)}
   catch(e){let code=e.message.split(',')[4]||e.message;errors[code]=(errors[code]||0)+1;continue}
   p.keys=keys.slice(4,7);p.diag=z;ok++;
   finitePool.push(p);
   if(z.clearance>0)near++;
   if(z.preliminary){accepted.push(p);passed++}
 }
 let cmp=(x,y)=>x.diag.optUm-y.diag.optUm;
 accepted.sort(cmp);finitePool.sort(cmp);
 return {...ans,top:accepted.slice(0,10),fastest:finitePool.slice(0,3),mechanical,ok,near,passed,errors}
}
function contrast(T){
   const {fix,ids,wg,ab,N,grey}=T;
   let ref=rear(fix,N);
   let origin=inverse(fix,ref,...fix.slice(23,29),N,fix[9],fix[10]);
   let trial=inverse(fix,ref,...fix.slice(23,29),[grey,N[1],N[2]],.11,.106);
   const tests=origin.roots.map(q=>confirm(fix,q,ref));
   if(Math.max(...tests.map(q=>Math.max(q.err,Math.abs(q.delta))))>1.e-12)throw Error('reference');
   const nom=finite(fix,ids.map(k=>wg[k]),ids.map(k=>ab[k]),4);
   const cases=[0,1].map(i=>pilot(T,606,150000,i));
   return {ref,origin,trial,tests,nom,cases};
}

console.log(JSON.stringify(contrast(inputs())));

