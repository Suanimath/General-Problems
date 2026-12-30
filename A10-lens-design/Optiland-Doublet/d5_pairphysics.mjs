// Exact three-line air-spaced paraxial closure in two thin lenses.
// f is the d-line effective focal length. Powers are in units 1/f,
// lengths in units f. Common image and equal field weights.
const sq=x=>x*x,S=a=>a.reduce((v,z)=>v+z,0),avg=a=>S(a)/a.length;
function material(n){
 let q=n.map(z=>(z-n[1])/(n[1]-1)),V=1/(q[0]-q[2]),P=q[0]*V;
 return {q,V,P}
}
function abc(p,q,d,l=0,r=0){
 const a=1-d*p,P=p+a*q,A=a-r*P,B=d+r*(1-d*q)+A*l,Ds=1-d*q-l*P;
 return {a,P,A,B,Ds}
}
function plane(three,f){
 let y0=6.25,t=[0,1.5,3].map(x=>Math.tan(x*Math.PI/180)*f);
 let coeff=three.map(t=>[t.A,-t.P]),lateral=three.map(t=>[t.B,t.Ds]);
 for(let j=0;j<2;j++){
   let mu=avg(lateral.map(t=>t[j]));lateral.forEach(v=>v[j]-=mu)
 }
 const moments=idx=>idx.map(([a,b])=>[a*a,a*b,b*b]);
 function Q(i){return 1e6/400*(sq(y0)/2*avg(moments(coeff).map(q=>q[i]))+avg(t.map(sq))*avg(moments(lateral).map(q=>q[i])))}
 let Q0=Q(0),Q1=Q(1),Q2=Q(2),B=-Q1/Q2;
 let z=coeff.map(([a,b])=>a+B*b),l=lateral.map(([a,b])=>a+B*b);
 return {L:B*f,axial:sq(y0)/2*avg(z.map(sq))*2500,lateral:avg(t.map(sq))*avg(l.map(sq))*2500,
   check:Q0+2*B*Q1+B*B*Q2,centroidFC:(l[0]-l[2])*t[2]*1e3};
}
function thin(g,f){
 let [u,v]=g.map(material);
 let F=u.q[0]/v.q[0],C=u.q[2]/v.q[2],k=(F-C)/(F*(1+u.q[2])-C*(1+u.q[0]));
 let A=1-k,ratio=-F/A/(A-k*u.q[0]),p=1/(1+A*ratio),q=ratio*p,d=k/p;
 let abc3=[0,1,2].map(i=>abc(p*(1+u.q[i]),q*(1+v.q[i]),d));
 let check=abc3.map(z=>z.A/z.P);
 let fc=-f*A*d*q/v.V*Math.tan(Math.PI/60)*1e3;
 let from=((abc3[0].B+A*abc3[0].Ds)-(abc3[2].B+A*abc3[2].Ds))*f*Math.tan(Math.PI/60)*1e3;
 let pc=-u.V/(v.V-u.V),qc=v.V/(v.V-u.V);
 let cot=[0,1,2].map(i=>abc(pc*(1+u.q[i]),qc*(1+v.q[i]),0));
 return {k,A,ratio,p,q,d,gap:d*f,check,fc,from,contact:{p:pc,q:qc,secondary:(v.P-u.P)/(v.V-u.V),minimum:plane(cot,f)},
     minimum:plane(abc3,f),V:[u.V,v.V],P:[u.P,v.P]};
}function thick(g,s) {
 let [c1,c2,c3,c4,t1,gap,t2,bfd,epd,f]=s;
 function one(n,c1,c2,t){
   let a=f*c1*(n-1),b=f*c2*(1-n),e=t/(n*f),p=a+b-e*a*b;
   return {p,l:e*b/p,r:e*a/p}
 }
 let comp=[0,1,2].map(i=>[one(g[0][i],c1,c2,t1),one(g[1][i],c3,c4,t2)]);
 let tri=comp.map(([a,b])=>abc(a.p,b.p,a.r+b.l+gap/f,a.l,b.r));
 let min=plane(tri,f);
 let trace=tri.map((z,i)=>{
   let [a,b]=comp[i];let D=a.r+b.l+gap/f;
   let A=z.A-bfd/f*z.P,B=z.B+bfd/f*z.Ds;
   let rel=(bfd/f+b.r)/z.a;
   let second=(D/z.a+a.l)*A;
   if(Math.abs(B-rel-second)>1e-12||Math.abs(z.A*z.Ds+z.B*z.P-1)>1e-12)throw Error('matrix');
   let path=[[1,0],[0,1]];
   for(let j=0;j<4;j++){
     let n=j%2?g[j>>1][i]:1,m=j%2?1:g[j>>1][i],K=s[j]*(m-n)*f;
     path=path.map(([h,u])=>{u-=K*h;return [h+u*s[j+4]/m/f,u]});
   }
   let err=Math.max(Math.abs(path[0][0]-A),Math.abs(path[1][0]-B),Math.abs(path[0][1]+z.P),Math.abs(path[1][1]-z.Ds));
   if(err>1e-11)throw Error('physical');
   return {p:a.p,q:b.p,l1:a.l,r1:a.r,l2:b.l,r2:b.r,D,A,B,power:z.P,A0:z.a,
    cond:rel,correction:second,error:err,BFL:f*z.A/z.P}
 })
 let fcd=j=>(trace[0][j]-trace[2][j])*f*Math.tan(Math.PI/60)*1e3;
 // Hold isolated thick-lens powers while suppressing the dispersion of their principal planes.
 let a0=comp[1][0],b0=comp[1][1],d0=gap/f+a0.r+b0.l;
 let fixed=comp.map(([a,b])=>abc(a.p,b.p,d0,a0.l,b0.r));
 return {trace,lateralFC3um:['cond','correction','B'].map(fcd),min,fixed:plane(fixed,f)}
}
const data={"d5_bestApex":[["SCHOTT:N-KZFS11","SUMITA:K-GFK68"],[[1.648275440062718,1.637749701171222,1.6332377829456044],[1.598444701900119,1.5923994219218724,1.589780021948662]],[0.005200894957211726,0.047766576103669446,0.043925379533245996,-0.021537192460632716,134.00638877874965,0.968230312616484,41.38092386808221,73.90314499061334,6.25,100.999999999996,-0.013970295125815824,1,8.901288575677421,10.910362935979236,-0.018878626811881245,0.030152548071369197]],"d5_bphUpper":[["OHARA:BPH5","CDGM:D-ZPK1A-25"],[[1.6656932811499545,1.6541148492012179,1.6492117046043637],[1.6267586772580824,1.6199897397473384,1.617035457534936]],[0.004920326780773578,0.04617630206558614,0.042377112069223885,-0.020161937875807622,139.64013577964346,0.9820472521120455,42.17158499679512,73.15255766274686,6.25,100.999999998,-0.018190397103950318,1,9.037348547536636,10.95931831600778,-0.018779499751544186,0.030224077618632727]],"r3fit90103":[["SCHOTT:N-KZFS11","HOYA:FCD505"],[[1.648275440062718,1.637749701171222,1.6332377829456044],[1.598844742390663,1.5928242844404696,1.590206058843811]],[0.005163687631613505,0.04741887517369087,0.04344020194362207,-0.021545093940697944,134.66093520396444,1.0180208836380045,41.06836095534977,74.17815789054082,6.25,100.999997,-0.013615929837854424,1,8.926295226415691,10.948773583111885,-0.018759705286248148,0.030044161520465525]],"r3fit90105":[["SCHOTT:N-KZFS11","CDGM:D-ZPK5"],[[1.648275440062718,1.637749701171222,1.6332377829456044],[1.598845219041491,1.5927999667494965,1.5901712006994453]],[0.005198916484189984,0.047747161483204244,0.04391331431620971,-0.02149741589701922,133.9883172428691,0.9669954093013968,41.395125472784244,73.87863053240858,6.25,100.999997,-0.014703631163527575,1,8.9015776672371,10.905286807539172,-0.018875125140600923,0.030153900302053366]],"d5_bestStrip":[["OHARA:BAH54","SUMITA:K-GFK68"],[[1.706584284569365,1.6950002648657956,1.690102238700174],[1.598444701900119,1.5923994219218724,1.589780021948662]],[0.006046408489312103,0.049985401716255706,0.04661680525352762,-0.024047153130581807,123.45445039619986,0.7540782874221147,43.989129053279335,72.45788873985896,6.25,100.99999998,-0.013106483466231111,1,8.201432425826768,10.659804992436046,-0.01990481324633968,0.0309938098314889]],"d5_bestSixAll":[["SCHOTT:N-KZFS11","HOYA:FCD505"],[[1.648275440062718,1.637749701171222,1.6332377829456044],[1.598844742390663,1.5928242844404696,1.590206058843811]],[0.0051636877102288785,0.04741887487643152,0.04344020188400321,-0.021545093490064674,134.66094055237969,1.0180208283191035,41.0683634860676,74.1781578641991,6.25,100.999999999996,-0.013615937384997778,1,8.9262953051003,10.948773725923095,-0.0187597046479698,0.030044160884397306]]};
const rows=Object.fromEntries(Object.entries(data).map(([k,[ids,g,s]])=>[k,{ids,thin:thin(g,s[9]),reverse:thin([g[1],g[0]],s[9]),real:thick(g,s)}]));
console.log(JSON.stringify(rows));
