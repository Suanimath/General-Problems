const a=[0.013879758874512309,0.05752820345280113,0.06140085032139192,0.000741339982559469,0.004427648583161767,0.17845323548636238,0.17845323548636238,-0.12099090150025243,-0.11916585229151969,0.00970586276496973,0.01742340611665634,-0.05603699785929435,0.013807953001315433,-0.01685242187410093,-0.06447480296527718,0.03855565883921119,2.0000600000000173,27.955549298846528,2.954507782844132,3.2102780703146565,2.000060000000017,0,10.638973397272462,0.03285297113850479,2.000060000000017,0.48864006432738377,3.200563155753687,4.9717419448861335,2.177975630378463,4.368491172684372,2.000060000000017,12.000062063489349,4.238319936013834,0.5,0.6923584261598126,1.3695252879152848,29.56625029922179],ns=[[1.5290161340589603,1.5233824143514276,1.5208342472242617],[1.6364580244938964,1.6233060123624972,1.617737185125359],[1.52901613405896,1.5233824143514274,1.5208342472242617],[1.5236811460999047,1.5171968997988172,1.51450020937735],[2.0596075763738098,2.0231892392916953,2.0088823319096267],[1.8982014728262084,1.8830000914874971,1.8765844621361512],[2.202610027694265,2.153999496628614,2.1353391532506225],[1.52901613405896,1.5233824143514274,1.5208342472242617]],al=[[0.12786754315447527,0.1353374793152527,0.13398042432139687],[0.0029927576063970072,0.0006957004725681769,0.0006018118617065267],[0.12786754315447524,0.1353374793152526,0.13398042432139684],[0.0002002003786568117,0.00010004969740753842,0.00020019305900059137],[0.0024867085152215263,0.00047482471371911164,0.00044243198611902104],[0.0018976586131793213,0.0005012537966868407,0.0004878194348991624],[0.005899992864181432,0.0006673384415741901,0.0010015014417669946],[0.12786754315447524,0.1353374793152526,0.13398042432139684]],ids=["MISC:Rubin-grey","unlocked","MISC:Rubin-grey","unlocked","unlocked","CDGM:H-ZLAF68C","SUMITA:K-PSFn215","MISC:Rubin-grey"];
// Standalone diagnostic for a single physical E3 / E4 contact.
// Store the geometrical lengths, NOT monochrome transmission weights, per ray.
// Pupil is specified on the actual marked surface in stop coordinates.
function system(a,ns,th,w) {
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
function measure(N,field,w,lambdaAlphas=al.map(a=>a[w]),testOffsets=[]) {
 const S=system(a,ns,field,w),b=N*N;
 const raw=new Float64Array(9*b),pt=new Float64Array(13),at=new Float64Array(b);
 const pix=Array.from({length:N},(_,j)=>2*j/(N-1)-1);
 const valid=new Int32Array(b);let count=0,launched=5;
 for(let y=0;y<N;y++)for(let x=Math.floor(N/2);x<N;x++) {
   if(pix[x]*pix[x]+pix[y]*pix[y]>1)continue;
   S.trace(pix[x],pix[y],pt);launched++;
   let i=x+N*y,j=(N-1-x)+N*y,op=0;
   for(let l=0;l<8;l++){op+=pt[l+5]*lambdaAlphas[l];raw[i*9+l]=raw[j*9+l]=pt[l+5]}
   raw[i*9+8]=raw[j*9+8]=S.phase(pt);
   at[i]=at[j]=Math.exp(-op*.5);
   valid[count++]=i;if(j!==i)valid[count++]=j;
 }
 const mu=new Float64Array(8);
 let E=0;
 for(let k=0;k<count;k++){
   const i=valid[k],e=at[i]**2;E+=e;
   for(let l=0;l<8;l++)mu[l]+=e*raw[i*9+l];
 }
 const ref=system(a,ns,field,1).chief;
 const otf=S.width.map((width,axis)=>{
   const inc=axis===0?N:1,L=20*S.wl/Math.abs(width)*(N-1),lag=Math.floor(L),frac=L-lag;
   const reg=-40*Math.PI*(S.chief[1-axis]-ref[1-axis]);
   const gx=new Float64Array(8),gy=new Float64Array(8),gp=new Float64Array(8);
   let re=0,im=0,q=0,z=0,overlap=0;
   for(let j=0;j<2;j++){
     const h=lag+j,t=j?frac:1-frac;
     for(let k=0;k<count;k++) {
       const l=valid[k],r=l+h*inc;if(r>=b||!at[r]||(!axis?false:(l%N+h>=N)))continue;
       const d=(width>0?-1:1)*(raw[l*9+8]-raw[r*9+8])+reg;
       const p=t*at[l]*at[r],x=p*Math.cos(d),y=p*Math.sin(d);
       re+=x;im+=y;q+=p;z+=t*.5*(at[l]-at[r])**2;overlap+=t;
       for(let g=0;g<8;g++){
         const u=.5*(raw[l*9+g]+raw[r*9+g]);
         gx[g]-=x*u;gy[g]-=y*u;gp[g]-=p*u;
       }
     }
   }
   return {lag:L,reg,flat:overlap/count,boundary:1-(q+z)/E,gradient:z/E,envelope:q/E,
      real:re/E,imag:im/E,magnitude:Math.hypot(re,im)/E,
      derivative:Array.from(gx,(u,i)=>[(u+re*mu[i]/E)/E,(gy[i]+im*mu[i]/E)/E,(gp[i]+q*mu[i]/E)/E])};
 });
 function resample(delta){
   let e=0;const d=new Float64Array(b);
   for(let k=0;k<count;k++){
      const i=valid[k];let extra=0;
      for(let g=0;g<8;g++)extra+=delta[g]*raw[i*9+g];
      d[i]=at[i]*Math.exp(-.5*extra);e+=d[i]*d[i];
   }
   return [e/count,...S.width.map((width,axis)=>{
      const inc=axis===0?N:1,L=otf[axis].lag,lag=Math.floor(L),frac=L-lag;
      let re=0,im=0,env=0;
      for(let j=0;j<2;j++) {
        const h=lag+j,t=j?frac:1-frac;
        for(let k=0;k<count;k++) {
          const l=valid[k],r=l+h*inc;if(r>=b||!d[r]||(axis && l%N+h>=N))continue;
          const phase=(width>0?-1:1)*(raw[l*9+8]-raw[r*9+8])+otf[axis].reg,p=t*d[l]*d[r];
          re+=p*Math.cos(phase);im+=p*Math.sin(phase);env+=p;
        }
      }
      return [re/e,im/e,env/e];
   })]
 }
 return {N,field,w,count,launched,T:E/count,meanL:Array.from(mu,x=>x/E),otf,offsets:testOffsets.map(resample)};
}


const sum=a=>a.reduce((x,y)=>x+y,0);
function summary(N) {
 const probes={};
 for (let i=0;i<8;i++){
   probes["grey"+(i+1)]=al.map((h,j)=>i===j?al[2].map((x,k)=>x-h[k]):[0,0,0]);
   probes["epsilon"+(i+1)]=al.map((h,j)=>[0,1,2].map(()=>i===j?1e-5:0));
 }
 for(const i of [0,2,4,7]){
   probes["clear"+(i+1)]=al.map((h,j)=>i===j?h.map(x=>-x):[0,0,0]);
 }
 const raw=[],mtf=[],angles=[],resamples={};
 for(const theta of [0,10,20,30]) {
   let rays=[0,1,2].map(w=>measure(N,theta,w,al.map(x=>x[w]),Object.values(probes).map(arr=>arr.map(x=>x[w]))));
   raw.push(...rays);
   Object.keys(probes).forEach((id,k)=>{
     let a=resamples[id]??={score:0,ideal:0,T:1};
     for (const f of rays)a.T=Math.min(a.T,f.offsets[k][0]);
     for (let t=1;t<=2;t++) {
       let z=[0,1,2].map(i=>sum(rays.map(r=>r.offsets[k][t][i]))/3);
       a.score+=(1-Math.hypot(z[0],z[1]))**2/8;
       a.ideal+=(1-z[2])**2/8;
     }
   });
   for(const ray of rays) delete ray.offsets;

   for (const axis of [0,1]){
      const freq=rays.map(r=>r.otf[axis]),avg=f=>sum(freq.map(f))/3;
      const x=avg(h=>h.real),y=avg(h=>h.imag),M=Math.hypot(x,y),B=avg(h=>h.boundary),I=avg(h=>h.gradient),P=avg(h=>h.envelope-h.magnitude),C=avg(h=>h.magnitude)-M;
      if(Math.abs(B+I+P+C+M-1)>1e-10)throw Error('residual');
      let deriv=freq.map(o=>o.derivative.map(([dx,dy,dq])=>[-(1-M)*(x*dx+y*dy)/(12*M),-(B+I)*dq/12]));
      mtf.push(M);
      angles.push({theta,axis,M,B,I,P,C,mono:avg(h=>h.magnitude),flat:avg(h=>h.flat),deriv});
   }
 }
 const score=f=>sum(angles.map(o=>f(o)**2/8));
 const base=score(o=>1-o.M),slope=al.map((v,i)=>[0,1].map(t=>[0,1,2].map(k=>sum(angles.map(o=>o.deriv[k][i][t])))));
 const weights=['B','I','P','C'].map(k=>sum(angles.map(o=>(1-o.M)*o[k]/8))/base);
 const check=slope.map((d,i)=>(resamples['epsilon'+(i+1)].score-base)/1e-5-sum(d[0]));
 return {N,base,weights,aligned:score(o=>1-o.mono),flatLimit:score(o=>1-o.flat),envelope:score(o=>o.B+o.I),boundaryAlone:score(o=>o.B),mtf,slopes:slope.map(q=>q.map(sum)),slope,check,resamples,angles,raw}
}
const rows=summary(256);


console.log(JSON.stringify(rows));
