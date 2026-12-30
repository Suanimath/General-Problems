// Exact cover of the Cartesian sixth power using eleven disjoint E4 sets.
// Use the pure functions from r5ast_spc_{dual,tree,bound}.mjs. No I/O.
// recover(model, labels) is handled by the caller so this can run in V8.
function sixCover(input,model,ops={}){
  const {oracle,design,verify,trees}=ops
  const assert=(x,msg)=>{if(!x)throw Error(msg)}
  const all={...input.glass,...input.catalog.new},G=Object.values(all),names=Object.keys(all)
  const labels=new Map(),bands={}
  const keys=["0","1","2","3a","3b","3c","4","5","6","7","8"]
  const breakpoints=[1.53,1.56,1.58,1.60,1.62,1.65,1.68,1.71]
  for(const h of keys)bands[h]=[]
  for(let j=0;j<G.length;j++){
    const n=G[j],key=n.join("/")
    if(input.excluded[names[j]]||labels.has(key))continue
    labels.set(key,j)
    let no=0
    while(no<breakpoints.length&&n[1]>breakpoints[no])no++
    const abbe=(n[1]-1)/(n[0]-n[2])
    const suffix=no===3?(abbe<=40?"a":abbe<=56?"b":"c"):""
    bands[no+suffix].push(j)
  }
  assert(labels.size===1501,"catalogue")
  function proposal(h){
    const order=["0","7","8"].includes(h)?[1,5,3,4,2,0]:[1,5,2,3,4,0]
    return {labels:{3:bands[h]},compact:true,order,probes:20,maxNodes:500,seeds:{1:[59,36]}}
  }
  if(ops.band!==undefined)return design(oracle,model,input,{...proposal(ops.band),...ops.control},ops.resume)
  const reached=new Set(),survivors=[],details=[]
  let total=0n,rejected=0n,least=Infinity,nTests=0,nPlanes=0,nSupports=0,nNodes=0
  for(const name of keys){
    const tree=trees?trees[name]:design(oracle,model,input,proposal(name))
    const domain=tree.options.labels[3]
    assert(!tree.options.radius&&Object.keys(tree.options.labels).join(",")==="3","wrong restriction")
    assert(tree.order.length===6&&new Set(tree.order).size===6,"missing lens")
    assert(tree.order.every(i=>Number.isInteger(i)&&i>=0&&i<6),"wrong lens")
    assert(domain.length===bands[name].length&&domain.every((v,k)=>v===bands[name][k]),"wrong band")
    for(const v of domain){assert(!reached.has(v),"overlap");reached.add(v)}
    const r=verify(input,model,tree,{freeGeo:true})
    assert(r.complete&&r.missing.length===0,"incomplete proof")
    assert(BigInt(r.total)===BigInt(domain.length)*1501n**5n,"domain count")
    assert(BigInt(r.excludedAtLeast)+BigInt(r.unresolved.length)===BigInt(r.total),"unresolved count")
    assert(r.threshold===.013235480,"threshold")
    total+=BigInt(r.total);rejected+=BigInt(r.excludedAtLeast)
    least=Math.min(least,r.least??Infinity)
    survivors.push(...r.unresolved)
    nTests+=tree.planes;nNodes+=tree.visited;nPlanes+=r.count.planes;nSupports+=r.count.eval
    details.push({name,size:domain.length,total:r.total,excluded:r.excludedAtLeast,unresolved:r.unresolved.length,
      nodes:tree.visited,proposals:tree.planes,retained:r.count.planes,eval:r.count.eval,least:r.least})
  }
  assert(reached.size===1501&&Array.from(labels.values()).every(j=>reached.has(j)),"missing spectrum")
  assert(total===1501n**6n&&rejected+BigInt(survivors.length)===total,"coverage")
  return {labels:labels.size,total:String(total),excluded:String(rejected),
    scope:"Rounded affine spot model and frozen footprint linear inequalities. No nonlinear or official proof.",
    grid:"5 fields x 3 lines x 5 radial x 6 azimuth (mirror half pupil)",threshold:.013235480,
    digest:{nNodes,nTests,nPlanes,nSupports,least},survivors,details}
}

