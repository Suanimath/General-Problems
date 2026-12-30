// Independent doublet model. Native focal length, one shared image
// distance optionally eliminated by a scalar least-squares projection.
const sq=x=>x*x,sum=a=>a.reduce((x,y)=>x+y,0);
function buildD(x,G,s){
 const c=x.slice(0,3).map(v=>v*.01),d=x.slice(3,6).map(v=>v*10),f=100+x[8],t=x[7];
 let st=[],focus=[],p=[],A0;
 for(let k of [1,0,2]){
    let A=1,B=0,C=0,D=1;const n=[1,G[0][k],1,G[1][k],1];
    for(let j=0;j<4;j++){
       if(j===3&&k===1){if(Math.abs(A)<1.e-5)return;A0=A;c[3]=(C+1/f)/((1-n[3])*A)}
       if(j===s||j===0&&s===10)st[k]=[A,B];
       let a=c[j]*(n[j+1]-n[j])
       C-=a*A;D-=a*B;
       if(s===4&&j===1)st[k]=[A+t*d[j]*C,B+t*d[j]*D];
       if(j===3&&s===11)st[k]=[A,B];
       if(j<3){A+=C*d[j]/n[j+1];B+=D*d[j]/n[j+1]}
    }
    if(!st[k]||Math.abs(st[k][0])<1e-6||Math.abs(C)<1e-9)return;
    focus[k]=-A/C;p[k]=-C;
 }
 const a=6.25*Math.abs(st[1][0]);d[3]=focus[1]+x[6]*.1;
 return {c,d,a,st,s,f,t,focus,p,A0}
}
function physicalD(x,G,s,quad,cache=null,fixed=false,fields=[0,1.5,3]){
 const conf=buildD(x,G,s);if(!conf)return;
 const {c,d,a,st,f,t,focus}=conf;
 let r=new Float64Array(4),ax,ay,vx,vy,si,co,colour,g=1e10,aim=0,kk=0,minDisc=1.;
 let seed=[],dist=[],result=[],slopes=[],cells=[],chief=[];
 const inside=s!==0&&s!==10;
 function sag(cur,R){return cur*R*R/(1+Math.sqrt(Math.max(1.e-12,1-cur*cur*R*R)))}
 function ray(x,y,last){
    let u=0,v=si,w=co,n=1,dprev=0;
    for(let j=0;j<4;j++){
       let h=x*x+y*y,S=w-c[j]*(x*u+y*v),delta=S*S-c[j]*c[j]*h;
       if(!(S>0&&delta>0))return false;
       let b=Math.sqrt(delta),L=c[j]*h/(S+b),z=L*w;
       x+=L*u;y+=L*v;
       if(last&&s===j){ax=x;ay=y;return true}
       if(!last){
         r[j]=Math.max(r[j],x*x+y*y);
         if(j)g=Math.min(g,d[j-1]+z-dprev);
         else if(s===10)g=Math.min(g,z);
         if(j===3&&s===11)g=Math.min(g,-z);
         dprev=z;
       }
       let m=j%2?1:G[j>>1][colour],k=n/m,T=1-k*k*(1-delta);
       if(!(T>0))return false;
       if(!last)minDisc=Math.min(minDisc,delta,T);
       let p=Math.sqrt(T)-k*b;
       u=u*k-p*c[j]*x;v=v*k-p*c[j]*y;w=w*k+p*(1-c[j]*z);n=m
       if(!(w>0))return false;
       if(last&&(j===1&&s===4||j===3&&s===11)){
           let l=((j===1?t*d[j]:0.)-z)/w;ax=x+l*u;ay=y+l*v;return true
       }
       const travel=(d[j]-z)/w;
       x+=travel*u;y+=travel*v;
    }
    ax=x;ay=y;vx=u/w;vy=v/w;
    return true;
 }
 let Y=new Float64Array(quad.length*6),U=new Float64Array(Y.length),Rz=0,Vz=0;
 for(let deg of fields){
   const theta=deg*Math.PI/180;si=Math.sin(theta);co=Math.cos(theta);
   let my=0,mv=0,idx=0;
   for(colour=0;colour<3;colour++){
     let [A,B]=st[colour];
     for(let i=0;i<quad.length;i++){
       let q=quad[i],tx=a*q[0],ty=a*q[1];
       let x=tx/A,y=(ty-B*si/co)/A;
       if(!inside){x=tx;y=ty-(s===0?sag(c[0],Math.hypot(tx,ty))*si/co:0)}
       else{
          if(cache){x=cache[kk];y=cache[kk+1]}
          let err=Infinity;
          for(let j=0;j<18;j++){
            if(!ray(x,y,true))return;
            let dx=ax-tx,dy=ay-ty;err=Math.max(Math.abs(dx),Math.abs(dy));
            if(err<3.e-13)break;
            let h=2e-6,X=ax,Y=ay;
            if(!ray(x+h,y,true))return;let a1=(ax-X)/h,c1=(ay-Y)/h;
            if(!ray(x,y+h,true))return;let b1=(ax-X)/h,d1=(ay-Y)/h;
            let D=a1*d1-b1*c1;
            x-=(dx*d1-dy*b1)/D;y-=(dy*a1-dx*c1)/D;
          }
          if(!(err<1e-9))return;
          aim=Math.max(aim,err);
       }
       seed.push(x,y);kk+=2;
       if(!ray(x,y,false))return;
       if(colour===1&&i===0)chief.push([ay,vy,deg?f*Math.tan(theta):0.])
       my+=ay*q[2]/3;mv+=vy*q[2]/3;
       Y[idx]=ax;U[idx++]=vx;Y[idx]=ay;U[idx++]=vy;
     }
   }
   for(let j=0;j<idx;j++){
      let w=1000*Math.sqrt(quad[(j>>1)%quad.length][2]/(3*fields.length));
      let u=w*(Y[j]-(j%2?my:0)),v=w*(U[j]-(j%2?mv:0));
      result.push(u);slopes.push(v);Rz+=u*v;Vz+=v*v;
   }
 }
 const df=fixed?0:-Rz/Vz;d[3]+=df;
 conf.df=df+.1*x[6];
 for(let i=0;i<result.length;i++)result[i]+=df*slopes[i];
 const slack=[];
 for(let [u,v,B]of chief){
    let err=B?(u+v*df)/B-1:0;
    dist.push(err);slack.push((.005-err)*f,(.005+err)*f);
 }
 const reserve=1.e-9;
 slack.push(.1-Math.abs(focus[0]-focus[2]),d[3]-60.,f-99.-reserve,101.-f-reserve)
 const rad=Array.from(r,q=>Math.sqrt(q)*1.001);
 let bl=rad.map((a,i)=>Math.max(rad[i&~1],rad[i|1]));
 for(let j of [0,2]){
    let n=G[j/2][1],V=(n-1)/(G[j/2][0]-G[j/2][2]),other=G[1-j/2];
    let phi=(n-1)*(c[j]-c[j+1]+d[j]*(n-1)/n*c[j]*c[j+1])
    slack.push(d[j]-2.,d[j]+sag(c[j+1],bl[j])-sag(c[j],bl[j])-1.,
        .99999-bl[j]*Math.max(Math.abs(c[j]),Math.abs(c[j+1])),(V>(other[1]-1)/(other[0]-other[2])?1:-1)*phi*f);
 }
 for(let i=0;i<3;i++)for(let j=i+1;j<4;j++)if(j!==i+1||i===1){
    let u=sum(d.slice(i,j)),h=Math.min(bl[i],bl[j]);
    slack.push(u,u+sag(c[j],h)-sag(c[i],h))
 }
 if(s===4)slack.push(t*d[1]-Math.max(0,sag(c[1],Math.min(a,bl[1]))),
       (1-t)*d[1]+Math.min(0,sag(c[2],Math.min(a,bl[2]))),t,1-t);
 if(s===10)slack.push(f*c[0]);if(s===11)slack.push(-f*c[3]);
 slack.push(d[3]-Math.max(0,sag(c[3],bl[3])));
 let raw=0;
 for(let j=0;j<fields.length;j++){
   let v=0;for(let k=0;k<6*quad.length;k++)v+=sq(result[6*quad.length*j+k]);
   cells.push(v);raw+=v
 }
 if(!Number.isFinite(raw+sum(slack)))return;
 return {conf,cells,raw,rms:Math.sqrt(raw),score:raw/400,result,slopes,slack,seed,aim,travel:g,minDisc,dist,rad};
}
function quadrature(n,m){
  const Q=[[0,0,0],[0,-1,0],[0,1,0]];
  for(let i=0;i<n;i++){
    let x=Math.cos(Math.PI*(i+.75)/(n+.5)),dp;
    for(let j=0;j<15;j++){
      let a=1,b=x;
      for(let k=1;k<n;k++){let c=((2*k+1)*x*b-k*a)/(k+1);a=b;b=c}
      dp=n*(x*b-a)/(x*x-1);
      if(Math.abs(b/dp)<2e-16)break;
      x-=b/dp;
    }
    let r=Math.sqrt((x+1)*.5),w=1/((1-x*x)*dp*dp*m);
    for(let k=0;k<m;k++){
      let a=(k+.5)*Math.PI/m;
      Q.push([r*Math.sin(a),r*Math.cos(a),w])
    }
  }
  if(Math.abs(Q.reduce((v,t)=>v+t[2],0)-1.)>1e-12)throw Error("weight");
  return Q;
}

 const seeds=[{"z":[0.49203267257923944,4.617630167118605,4.237711155712515,13.964012501102086,0.09820473122046783,4.217158216831132,-0.5995910359921204,0.28878057553843195,0.999997],"slot":10,"ids":["OHARA:BPH5","CDGM:D-ZPK1A-25"],"optics":[[1.6656932811499545,1.6541148492012179,1.6492117046043637],[1.6267586772580824,1.6199897397473384,1.617035457534936]]},{"z":[0.5200895375334729,4.776657583871115,4.385216762382267,13.400637445602138,0.09682302955598873,4.163380661335644,-0.445773292427566,0.28878057553843195,-0.999997],"slot":10,"ids":["OHARA:BPH5","CDGM:D-ZPK1A-25"],"optics":[[1.6656932811499545,1.6541148492012179,1.6492117046043637],[1.6267586772580824,1.6199897397473384,1.617035457534936]]},{"z":[0.5200894957211726,4.776657610366945,4.3925379533246,13.400638877874965,0.0968230312616484,4.138092386808221,-0.719098759127295,0.5,0.9999999999960001],"slot":10,"ids":["SCHOTT:N-KZFS11","SUMITA:K-GFK68"],"optics":[[1.648275440062718,1.637749701171222,1.6332377829456044],[1.598444701900119,1.5923994219218724,1.589780021948662]]}];
// Same physical rays. Undo 1/3 field weight for the per-field budget.
// Zero x centroid follows from reflecting the sampled half disk.
function components(v,Q,beta=1.,gamma=beta){
 let L=Q.length,P=[0,0,0,0,0],lines=[],g=[],deltas=[],proj=0;
 for(let j=0;j<3;j++){
    let Z=0,T=0,A=0,B=0,M=0,lat=0,D=[];
    for(let k=0;k<3;k++){
       let start=(3*j+k)*2*L,a=0,b=0,y=0,t=0,focus=[];
       for(let i=0;i<L;i++){
          let w=Math.sqrt(Q[i][2]);
          y+=v.result[start+2*i+1]*w;t+=v.slopes[start+2*i+1]*w*.001;
       }
       lat+=y*y;
       for(let h=0;h<2;h++){
          let aa=0,bb=0;
          for(let i=0;i<L;i++){
             let w=h?Math.sqrt(Q[i][2]):0,s=start+2*i+h,X=v.result[s]-w*y,U=v.slopes[s]*.001-w*t;
             Z+=X*X;aa+=U*U;bb+=X*U
          }
          T+=bb*bb/aa;a+=aa;b+=bb;focus.push(-bb/aa);
       }
       M+=b*b/a;A+=a;B+=b;
       D.push({start,y,t,focus,shift:b/a})
    }
    for(let {start,y,t,shift} of D){
      for(let i=0;i<2*L;i++){
         let w=i%2?Math.sqrt(Q[i>>1][2]):0,s=start+i;
         let p=(shift-B/A)*(.001*v.slopes[s]-w*t),q=w*y;
         proj+=sq(p+q);
         if(beta!==1||gamma!==1)v.result[s]+=(Math.sqrt(beta)-1)*p+(Math.sqrt(gamma)-1)*q;
      }
    }
    let H=B*B/A,z=[Z-T,T-M,M-H,H,lat].map(x=>x*3);
    for(let i=0;i<5;i++)P[i]+=z[i];
    lines.push(z);g.push(D.map(x=>x.focus));deltas.push(D.map(x=>[x.y*3,-x.shift]));
 }
 let G=P[0]+P[1]+P[3],C=P[2]+P[4];
 if(Math.abs(G+C-3*v.raw)>1e-8*(1+v.raw)||Math.abs(3*proj-C)>1e-8*(1+v.raw))throw Error('decomposition');
 v.raw=(G+beta*P[2]+gamma*P[4])/3;
 return {G,C,P,lines,g,deltas};
}

function decompose(v,Q){
 let D=components(v,Q),sums=[0,0,0,0],details=[],L=Q.length;
 for(let j=0;j<3;j++){
    let weights=[];
    for(let k=0;k<3;k++){
       let a=0,t=0,p=(j*3+k)*2*L;
       for(let i=0;i<L;i++){
         t+=Math.sqrt(Q[i][2])*v.slopes[p+2*i+1]*.001;
         a+=sq(.001*v.slopes[p+2*i])+sq(.001*v.slopes[p+2*i+1]);
       }
       weights.push((a-t*t)*3.);
    }
    let [F,d,C]=D.deltas[j],a=weights[0],b=weights[1],c=weights[2];
    let axial=(a*F[1]+c*C[1])/(a+c)-d[1],lat=(F[0]+C[0])*.5-d[0];
    let u=[sq(F[1]-C[1])*a*c/(a+c),sq(axial)*b*(a+c)/(a+b+c),sq(F[0]-C[0])/6,2*sq(lat)/9];
    if(Math.abs(u[0]+u[1]-D.lines[j][2])+Math.abs(u[2]+u[3]-D.lines[j][4])>1.e-9*(1+D.C))throw Error('split');
    for(let i=0;i<4;i++)sums[i]+=u[i];
    details.push({weights,u,axial,lat});
 }
 return {G:D.G,C:D.C,sums,details};
}
function spectrum(z,glasses,s,Q){
 // lambda is an interpolation coordinate, not the wavelength.
 // The centre material is varied only in a diagnostic calculation.
 // Replace F and C slots in turn to keep the real d-line geometry,
 // its physical stop and the unique sensor frozen.
 let mix=glasses.map(a=>(a[1]-a[2])/(a[0]-a[2]));
 function measure(x,y){
    let H=glasses.map((a,k)=>[(k?y:x)*(a[0]-a[2])+a[2],a[1],a[2]]);
    let b=physicalD(z,H,s,Q,null,true);
    let M=components(b,Q);
    return M.deltas.flatMap(([F,d])=>[F[1]-d[1],F[0]-d[0]]);
 }
 let F=measure(1,1),C=measure(0,0);
 let P=mix.map(r=>{
     let at=measure(r,r);
     let chord=F.map((t,i)=>t*r+(1-r)*C[i]),b=chord.map((t,i)=>t-at[i]);
     return {r,material:at,curve:b,chord};
 });
 return {mix,FminusD:F,CminusD:C,paths:P};
}


let rows=[];
for(let {z,optics,slot}of seeds)for(let n of [16,32]){
 let Q=quadrature(n,2*n),v=physicalD(z,optics,slot,Q,null,true);
 rows.push({n,score:v.score,...decompose(v,Q),...spectrum(z,optics,slot,Q)})
}
console.log(JSON.stringify(rows));
