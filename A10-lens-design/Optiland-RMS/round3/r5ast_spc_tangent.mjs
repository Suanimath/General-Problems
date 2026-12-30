// Exact line minimization of a piecewise quadratic model on a product of
// real-catalogue line segments. Interior minima diagnose missing spectra.
function segmentFit(oracle,labels,options={}){
  const {max,min,abs}=Math
  const id=labels.map((v,i)=>i),dims=labels.length
  const caps=options.caps||labels.map(()=>1),floor=options.floor||labels.map(()=>0)
  const assign=x=>labels.map(([h,k],i)=>[h,k,x[i]])
  const encode=x=>oracle.encode(assign(x))
  if(new Set(labels.map(l=>l[0])).size!==dims)throw Error("one segment per lens")
  const basis=labels.map(([j,g])=>oracle.encode([[j,g]]))
  const dot=(x,y)=>x.reduce((s,t,i)=>s+t*y[i],0)
  let t=(options.start||floor).slice(),path=[],initial=oracle.result(encode(t),true)
  const rounds=options.rounds||20
  for(let k=0;k<rounds;k++){
    const before=t.slice()
    const order=k%2?id.slice().reverse():id
    for(const i of order)if(floor[i]<caps[i]){
      const l=t.slice(),r=t.slice()
      l[i]=floor[i];r[i]=caps[i]
      const a=oracle.line(encode(l),encode(r))
      if(!a.complete||!Number.isFinite(a.minimum))throw Error("unstable interval")
      t[i]=l[i]+a.alpha*(r[i]-l[i])
    }
    const m=oracle.result(encode(t),true)
    const p=basis.map(u=>dot(m.gradient,u))
    const residual=max(...id.map(i=>t[i]===floor[i]?max(0,-p[i]):t[i]===caps[i]?max(0,p[i]):abs(p[i])))
    const moved=max(...t.map((v,i)=>abs(v-before[i])))
    path.push({t:t.slice(),value:m.price,gradient:p,active:m.active,residual,moved})
    if(moved<1e-8||residual<1e-9)break
  }
  const best=oracle.result(encode(t),true)
  return {labels,options,t,goal:assign(t),initial,best,path}
}
