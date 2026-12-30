// Adaptive witness generation. The real catalogue is never rounded to a seed.
// All pruning decisions here are proposals for the separate integer checker.
function designTree(oracle,d,input,options={},resume=null){
  const order=options.order||[3,4,5]
  const maxNodes=options.maxNodes||100
  const threshold=options.threshold??.01323558
  const saved=resume?.saved?.slice()??[],tasks=resume?.pending?.slice()??[{}],ids=input.source.trials[0].anchor.q.ids
  let planes=resume?.planes||0,visited=resume?.visited||0,stored=resume?.stored||0
  if(resume&&JSON.stringify({...resume.options,maxNodes})!==JSON.stringify(options))throw Error("inconsistent branch")
  const G=Object.values({...input.glass,...input.catalog.new})
  while(tasks.length&&saved.length<maxNodes){
    const prefix=tasks.shift(),h=Object.keys(prefix).length
    const lens=order[h],allowed=order.slice(h+1)
    const seeds=options.seeds?.[lens]||[ids[lens]]
    const settings={lens,hull:allowed.length>0,box:false,dv:0,dx:0,allowed,seeds,forced:prefix,
      radius:options.radius,labels:options.labels,probes:options.probes||100,threshold,ridge:options.ridge??1.e-10}
    const r=oracle(d,input,settings)
    let selected=r.samples
    if(options.compact){
      // Retain only a cover of the excluded catalogue items. Every decision
      // will be made anew by certify(), with unrounded integer arithmetic.
      const target=new Set(r.values.filter(a=>a[1]>=threshold+1.e-8).map(a=>a[0]))
      const rest=selected.map(p=>{
        const x=G[p.j]
        const covered=Array.from(target).filter(h=>{
          const a=G[h]
          return p.value+p.normal[0]*(a[0]-x[0])+p.normal[1]*(a[1]-x[1])+p.normal[2]*(a[2]-x[2])>=threshold
        })
        const indices=[],mu=[]
        p.indices.forEach((h,k)=>{if(h>=0&&p.mu[k]>0){indices.push(h);mu.push(p.mu[k])}})
        return {point:{u18:p.u.slice(23),indices,mu},covered}
      })
      selected=[]
      while(target.size){
        let best=-1,count=0
        for(let i=0;i<rest.length;i++){
          let n=0;for(const j of rest[i].covered)if(target.has(j))n++
          if(n>count){best=i;count=n}
        }
        if(best<0)throw Error("cover failure")
        selected.push(rest[best].point)
        for(const j of rest[best].covered)target.delete(j)
      }
    }
    stored+=selected.length
    const node={prefix,lens,n:r.n,planes:selected,stats:r.stats,possible:r.possible}
    saved.push(node)
    planes+=r.samples.length
    visited+=1
    if(allowed.length)for(const i of r.possible)tasks.push({...prefix,[lens]:i})
  }
  return {order,options,visited,planes,stored,threshold,pending:tasks,saved}
}




