// Independent exact check of the allocation identities. Run with
// node r5_exact.mjs. Only the final counts are printed.
function principalProof(count=400){
  let seed=1211087;
  function rnd(k){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed%k}
  const gcd=(a,b)=>{while(b){const h=a%b;a=b;b=h}return a<0n?-a:a};
  const F=(a,b=1n)=>{a=BigInt(a);b=BigInt(b);if(b===0n)throw Error("singular");const c=gcd(a,b)*(b<0n?-1n:1n);return [a/c,b/c]};
  const eq=(a,b)=>{if(a[0]!==b[0]||a[1]!==b[1])throw Error(a+" != "+b)};
  const one=F(1),zero=F(0),P=(...u)=>u.reduce(([a,b],[c,d])=>F(a*c,b*d),one),
    S=(...u)=>u.reduce(([a,b],[c,d])=>F(a*d+b*c,b*d),zero),
    N=([a,b])=>[-a,b],D=(a,[b,c])=>P(a,F(c,b));
  const T=(s)=>[one,s,zero,one],L=(p)=>[one,zero,N(p),one],
    mul=([a,b,c,d],[e,f,g,h])=>[S(P(a,e),P(b,g)),S(P(a,f),P(b,h)),S(P(c,e),P(d,g)),S(P(c,f),P(d,h))];
  function air({e,p,n,l,r}){
    const a=D(P(p,r),e),b=D(P(p,l),e),front=D(a,S(n,N(one))),back=D(N(b),S(n,N(one)));
    const petz=D(P(S(n,N(one)),S(front,N(back))),n);
    const direct=mul(L(b),mul(T(e),L(a)));
    const decomposition=mul(T(r),mul(L(p),T(l)));
    direct.forEach((a,k)=>eq(a,decomposition[k]));
    return {matrix:direct,petz,front,back}
  }
  function system(list,g){
    let u=T(zero),stop,p=zero;
    for(let k=0;k<6;k++){
      let y=air(list[k]);u=mul(y.matrix,u);p=S(p,y.petz);
      if(k===2)stop=u;
      if(k<5)u=mul(T(g[k]),u);
    }
    return {u,stop,p}
  }
  const e=(p,l,r)=>S(l,r,N(P(p,l,r)));
  let rows={seed,systems:0,matrix:0,stop:0,petzval:0,quadratic:0,stationaryCheck:0,negative:0,backwards:0,attempts:0};
  while(rows.systems<count){
    rows.attempts++;
    let z=[],gap=[],change=[],res=[];
    for(let k=0;k<6;k++){
      let p=F(((rnd(27)+1)*(rnd(5)<2?-1:1)),501),l=F(rnd(147)-48,11),r=F(rnd(201)-90,13),n=F(140+rnd(66),100);
      gap.push(F(1+rnd(140),20));z.push({p,l,r,n,e:e(p,l,r)})
    }
    if(z.some(({l,r,e})=>!l[0]||!r[0]||!e[0]))continue;
    let Y=system(z,gap);
    for(let k=0;k<6;k++){
      let {p,l,r}=z[k],n=F(141+rnd(57),100),s=P(n,air(z[k]).petz),
        h=(k===0||k===3),b=h?l:r;
      let q=S(s,N(p)),t=S(P(b,p,s),N(q));
      if(!t[0])break;
      let u=D(P(q,b),t);
      if(h)r=u;else l=u;
      let w=e(p,l,r);
      if(!w[0])break;
      res.push({p,l,r,n,e:w})
    }
    if(res.length!==6)continue;
    let g=gapi=>S(gap[gapi],z[gapi].r,N(res[gapi].r),z[gapi+1].l,N(res[gapi+1].l)),
       g1=[0,1,2,3,4].map(g);
    const same=(A,B)=>{for(let j=0;j<4;j++){eq(A.u[j],B.u[j]);eq(A.stop[j],B.stop[j])}
       rows.matrix+=4;rows.stop+=4};
    let Z=system(res,g1);
    same(Y,Z);eq(Y.p,Z.p);rows.petzval++;
    for(let j of [0,1,3,4]){
      let s=F(rnd(161)-80,70),a=z[j],b=z[j+1],
        H=S(one,N(P(a.p,a.l))),K=S(one,N(P(b.p,b.r))),E=a.e,G=b.e,
        U=D(P(a.p,a.p,a.l,a.l),P(a.n,E)),V=D(P(b.p,b.p,b.r,b.r),P(b.n,G));
      let w=z.slice(),r=S(a.r,s),l=S(b.l,N(s));
      w[j]={...a,r,e:e(a.p,a.l,r)};w[j+1]={...b,l,e:e(b.p,l,b.r)};
      if(!w[j].e[0]||!w[j+1].e[0])continue;
      let W=system(w,gap);
      same(Y,W);
      let d=S(Y.p,N(W.p)),A=N(S(P(d,H,K),P(U,K),P(V,H))),
          B=S(P(d,S(P(H,G),N(P(K,E)))),P(U,G),N(P(V,E))),C=P(d,E,G);
      eq(S(P(A,s,s),P(B,s),C),zero);rows.quadratic++;
      // Unsquared derivative leverage identity U*E = (p*l)^2/n.
      eq(P(U,E,a.n),P(a.p,a.p,a.l,a.l));eq(P(V,G,b.n),P(b.p,b.p,b.r,b.r));
      rows.stationaryCheck+=2;
    }
    rows.backwards+=g1.filter(y=>y[0]<0n).length;
    rows.negative+=z.filter(y=>y.p[0]<0n).length;
    rows.systems++;
  }
  return rows;
}
console.log(JSON.stringify(principalProof()));
