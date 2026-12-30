/* A two-multiplier linear certificate for the gap. Let A=P d-eR and
   E be camera power residual. At a physical point, both A and E vanish.
   If B + y E + z A is strictly negative at both feasible endpoints then
   B (the sensor distance margin) cannot be nonnegative.
   The incremental LP finds trial multipliers only. Every accepted sign
   has a separate directed interval check on all Bernstein coefficients. */
function strictGap(A,detail=false){
 const B=[A.B0,A.B1],E=[A.E0,A.E1],G=[A.A0,A.A1];
 if(![...B,...E,...G].every(x=>x?.v))return false;
 const vsize=B[0].v.length;
 for(let k of [...B,...E,...G])if(k.shape.some((n,i)=>n!==B[0].shape[i]))throw Error('mixed degrees');
 function scale(a){
    let h=0;
    for(let v of a)for(let x of v.v)h=Math.max(h,Math.abs(x));
    return h;
 }
 const sb=scale(B),se=scale(E),sg=scale(G);
 if(!(sb>0&&se>0&&sg>0))return false;
 const px=new Float64Array(vsize),py=new Float64Array(vsize),pc=new Float64Array(vsize);
 let x=0,y=0,j=0;
 // Alternating the two endpoints keeps the contact constraints balanced.
 for(let k=0;k<vsize;k+=2)for(let t=0;t<2;t++){
    const a=(E[t].v[k]+E[t].v[k+1])*.5/se,b=(G[t].v[k]+G[t].v[k+1])*.5/sg;
    const c=-(B[t].v[k]+B[t].v[k+1])*.5/sb-2e-9;
    px[j]=a;py[j]=b;pc[j]=c;
    if(a*x+b*y>c){
       const norm=a*a+b*b;
       if(!(norm>0))return false;
       const X=c*a/norm,Y=c*b/norm;
       let l=-1e15,h=1e15;
       for(let i=0;i<j;i++){
          let p=b*px[i]-a*py[i],q=pc[i]-X*px[i]-Y*py[i];
          if(p>0)h=Math.min(h,q/p);else if(p<0)l=Math.max(l,q/p);else if(q<0)return false;
          if(h<l)return false;
       }
       const u=Math.max(l,Math.min(h,0));
       x=X+u*b;y=Y-u*a;
    }
    j++;
 }
 const re=x*sb/se,rg=y*sb/sg;
 if(!Number.isFinite(re)||!Number.isFinite(rg))return false;
 const up=t=>t+(Math.abs(t)*2**-50+Number.MIN_VALUE);
 let margin=-Infinity;
 for(let t=0;t<2;t++){
    const b=B[t].v,e=E[t].v,g=G[t].v;
    for(let k=0;k<vsize;k+=2){
       const a1=up(re*e[re<0?k:k+1]),a2=up(rg*g[rg<0?k:k+1]);
       const lift=up(a1+a2);
       if(!(b[k+1]<-lift))return false;
       margin=Math.max(margin,(b[k+1]+lift)/sb);
    }
 }
 return detail?{re,rg,margin}:true;
}

