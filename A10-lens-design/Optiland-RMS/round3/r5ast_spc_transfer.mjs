// Rear-group material replacement on a fixed d-line paraxial fibre.
// The finite-aperture result must be re-aimed and re-optimized by runSPC.
// Source geometry and old common mechanical radii belong to the same audit.
function transfer(input,source,radii,options={}){
  const {abs,max,min,sqrt,hypot}=Math
  const values={...input.glass,...input.catalog.new}, G=Object.values(values),names=Object.keys(values)
  const real=new Map()
  for(let j=0;j<G.length;j++)if(!input.excluded[names[j]]&&!real.has(G[j].join("/")))real.set(G[j].join("/"),j)
  const ids=Array.from(real.values())
  if(ids.length!==1501)throw Error("catalogue")
  const initial=input.source.trials[0].anchor.q.ids
  const {c:C,d:T,N:Ns}=source
  const R=radii
  const matrix=(c,d,N,w)=>{
    let A=1,B=0,C=0,D=1
    for(let j=0;j<c.length;j++){
      const p=c[j]*(N[j+1][w]-N[j][w]),t=d[j]/N[j+1][w]
      C-=p*A;D-=p*B
      A+=t*C;B+=t*D
    }
    return [A,B,C,D]
  }
  const air=(p,q,g)=>{
    const K=p+q-g*p*q
    if(abs(K)<1.e-8)throw Error("singular pair")
    return {p,q,g,K,left:g*q/K,right:g*p/K}
  }
  const pair=k=>air((1-Ns[k][1])*C[k],(Ns[k+2][1]-1)*C[k+1],T[k])
  const a=pair(7),b=pair(9),n4=Ns[7][1],n5=Ns[9][1],n6=Ns[11][1]
  const reduced=[T[6]/n4+a.left,T[8]/n5+a.right+b.left,T[10]/n6+b.right]
  const waves=[0,1,2],target=waves.map(w=>matrix(C,T,Ns,w))
  const plus=options.reserve??.001
  const p0=C[6]*(n4-1),q0=C[11]*(1-n6)
  const r=min(R[9],R[10])
  const sag=(c,x)=>c*x*x/(1+sqrt(1-(x*c)**2))
  const make=(i,j,k,mode,qScale,shift=0)=>{
    const x=G[i][1],y=G[j][1],z=G[k][1],c=C.slice(),d=T.slice(),N=Ns.slice()
    N[7]=G[i];N[9]=G[j];N[11]=G[k]
    c[6]=p0/(x-1);c[11]=q0/(1-z)
    const split=mode==="share"?0:mode==="scaled"?(C[7]-C[8])*(n5-n4)/(y-x):C[7]-C[8]
    d[7]=options.gap??max(1e-5,T[7])
    // Solve (1-x)(s+split)+(y-1)s-g(1-x)(s+split)(y-1)s=K.
    const h=d[7]*(x-1)*(y-1),D=y-x+h*split,P=a.K+(x-1)*split
    if(!(D>.08&&D*D+4*h*P>0))return
    c[8]=2*P/(D+sqrt(D*D+4*h*P));c[7]=c[8]+split
    const A=air(c[7]*(1-x),c[8]*(y-1),d[7])
    // Move the first E6 surface while preserving K_56 *and* the old
    // required aperture. Solve the edge-clearance fixed point by iteration.
    const q=b.q*qScale
    c[10]=q/(z-1)
    let err
    for(let m=0;m<24;m++){
      c[9]=(b.K-q)/((1-y)*(1-q*d[9]))
      const g=max(plus,plus+shift+sag(c[9],r)-sag(c[10],r))
      err=abs(d[9]-g)
      d[9]=g
      if(err<1.e-12)break
    }
    if(!(err<1.e-11))return
    c[9]=(b.K-q)/((1-y)*(1-q*d[9]))
    const B=air(c[9]*(1-y),q,d[9])
    d[6]=x*(reduced[0]-A.left)
    d[8]=y*(reduced[1]-A.right-B.left)
    d[10]=z*(reduced[2]-B.right)
    const margin=[80-d.reduce((s,t)=>s+t)]
    for(let a=6;a<=11;a++){
      const m=a===11?R[a]:min(R[a],R[a+1])
      margin.push(d[a]-(a===11?10:a%2?0:2),.992-abs(c[a])*R[a])
      if(a!==11)margin.push(d[a]+sag(c[a+1],m)-sag(c[a],m)-(a%2?0:1))
    }
    const gap=min(...margin)
    if(!(gap>=0))return
    const deviations=waves.map(w=>matrix(c,d,N,w).map((t,k)=>t-target[w][k]))
    const error=max(...deviations[1].map(abs))
    if(!(error<3.e-11))throw Error("matrix error "+error)
    const metric=deviations.map(([a,b,c,d])=>1000*hypot(6*a,.24*b,6*c*2,.24*d*2))
    const rank=hypot(metric[0],metric[2])
    const geom={...source,c,d,N}
    const group=[i,j,k]
    return {group,names:group.map(i=>names[i]),mode,qScale,shift,rank,metric,error,gap,
            geom,e6Shift:d[6]+d[7]+d[8]+d[9]-T[6]-T[7]-T[8]-T[9]}
  }
  const E4=options.E4||[initial[3]],E5=options.E5||[393,1441,1523,1269]
  const E6=options.E6||ids.filter(i=>abs(G[i][1]-n6)<(options.e6Width??.09))
  const q=options.qScale||[.9,.95,1,1.05,1.1]
  const shifts=options.shifts||[0]
  const modes=options.modes||["share","scaled"]
  for(const k of [...E4,...E5,...E6])if(!ids.includes(k))throw Error("inadmissible material "+k)
  const groups=[]
  let attempts=0,passed=0
  for(const j of E5)for(const mode of modes){
    const result=[]
    for(const i of E4)for(const k of E6)for(const x of q)for(const w of shifts){
      attempts++
      const t=make(i,j,k,mode,x,w)
      if(t){result.push(t);passed++}
    }
    result.sort((a,b)=>a.rank-b.rank)
    const used=new Set(),selected=[]
    for(const x of result){
      const key=x.group.join(",")
      if(used.has(key))continue
      used.add(key)
      if(selected.length<(options.keep??5))selected.push(x)
    }
    groups.push({j,mode,total:result.length,diverse:used.size,selected})
  }
  return {options,attempts,passed,target,reference:[a,b],reduced,E4,E5,E6,groups}
}
