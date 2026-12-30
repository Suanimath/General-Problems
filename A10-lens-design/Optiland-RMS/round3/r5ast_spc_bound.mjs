// Verify the generated witnesses by integer arithmetic. The result is about the
// specified rounded local affine model only. It is not an interval certificate
// for the exact refraction equations or for the competition.
function certify(input, model, archive, options={}){
  const assert=(x,msg)=>{if(!x)throw Error(msg)}
  const {D:base,B}=model.integerGram
  assert(base===1e12&&B.length===42,"model")
  const D=BigInt(base),D2=D*D,D4=D2*D2
  const toInt=x=>BigInt(Math.round(base*x))
  const target=2n*D*D2*BigInt(options.threshold??13235480000)
  const range=n=>Array.from({length:n},(_,i)=>i)
  const dot=(x,y)=>{let s=0n;for(let j=0;j<x.length;j++)s+=x[j]*y[j];return s}
  const g=range(41).map(i=>BigInt(B[i+1][0]))
  const H=range(41).map(i=>range(41).map(j=>BigInt(B[1+Math.max(i,j)][1+Math.min(i,j)])))
  // Fraction-free inversion of the 23 dimensional geometry block. The
  // integer adjugate lets us cancel the geometry term in every dual cut.
  let det=1n,adj
  if(options.freeGeo){
    const ix=range(23),T=ix.map(i=>[...H[i].slice(0,23),...ix.map(j=>i===j?1n:0n)])
    for(const k of ix){
      const p=T[k][k]
      assert(p>0n,"positive leading minor")
      for(const i of ix)if(i!==k){
        const q=T[i][k]
        for(let j=0;j<46;j++)if(j!==k){
          const z=p*T[i][j]-q*T[k][j]
          assert(z%det===0n,"Bareiss exact division")
          T[i][j]=z/det
        }
        T[i][k]=0n
      }
      det=p
    }
    adj=T.map(r=>r.slice(23))
    for(const i of ix)for(const j of ix)
      assert(dot(adj[i],H[j])===(i===j?det:0n),"adjugate")
  }
  const den=2n*D4*det*det,threshold=target*det*det
  const value=x=>Number((x*10n**17n)/den)/1e17
  const energy=BigInt(B[0][0])*D2*det*det
  const A=model.A.map(r=>r.map(toInt)),s=model.margin.map(toInt)
  const I=range(41),box=range(23).map(i=>toInt(i<11?(options.dv??2):i===22?12:(options.dx??12)))
  const glass={...input.glass,...input.catalog.new},G=Object.values(glass),names=Object.keys(glass)
  const excluded=new Set(Object.keys(input.excluded)),real=new Map()
  G.forEach((v,i)=>{const k=v.join("/");if(!excluded.has(names[i])&&!real.has(k))real.set(k,i)})
  const ids=Array.from(real.values()),L=ids.length
  assert(L===1501,"catalogue")
  const glassInt=G.map(v=>v.map(toInt)),mat=model.mat.map(v=>v.map(toInt))
  const delta=mat.map(n=>glassInt.map(v=>v.map((x,k)=>x-n[k])))
  const fixed=input.source.trials[0].anchor.q.ids
  for(const j of [0,1,2,3,5])assert(delta[j][fixed[j]].every(x=>x===0n),"wrong base")
  const count={planes:0,eval:0}
  // Restrict only when explicitly recorded in the proposal tree. The metric
  // is the maximum raw F,d,C change from the *real* original catalogue item.
  const radius=archive.options?.radius
  if(radius)assert(archive.order&&radius.length===6,"tree domains")
  const domains=range(6).map(k=>{
    if(archive.options?.labels?.[k]){
      const list=archive.options.labels[k]
      assert(archive.order&&list.length&&list.every(j=>ids.includes(j))&&list.length===new Set(list).size,"labels")
      return list
    }
    if(radius?.[k]==null)return ids
    const origin=glassInt[fixed[k]],tol=toInt(radius[k])
    assert(tol>=0n,"radius")
    return ids.filter(j=>glassInt[j].every((x,i)=>x>=origin[i]-tol&&x<=origin[i]+tol))
  })
  const size=J=>J.reduce((a,k)=>a*BigInt(domains[k].length),1n)
  const pack=n=>n<=BigInt(Number.MAX_SAFE_INTEGER)?Number(n):String(n)
  function supports(test,k,flexible,forced){
    const labels=domains[k],current=labels.map(()=>null)
    for(const p of test){
      if(p.u18)assert(adj&&p.u18.length===18,"free geometry only")
      const u0=p.u18?[...range(23).map(()=>0n),...p.u18.map(toInt)]:p.u.map(toInt)
      const u=u0.map(x=>x*det)
      const rhs0=g.map(x=>-D*x)
      let mech=0n
      for(let j=0;j<p.indices.length;j++){
        const h=p.indices[j]
        if(h<0)continue
        const t=toInt(Math.max(0,p.mu[j]))
        mech+=t*s[h]
        for(let i=0;i<I.length;i++)rhs0[i]+=D*t*A[h][i]
      }
      if(adj){
        const rhs=rhs0.slice(0,23)
        for(let i=0;i<23;i++)for(let j=23;j<41;j++)rhs[i]-=H[i][j]*u0[j]
        for(let i=0;i<23;i++)u[i]=dot(adj[i],rhs)
      }
      const Hu=H.map(v=>dot(v,u))
      const W=Hu.map((x,i)=>(x-det*rhs0[i])*det)
      let bias=energy-dot(u,Hu)-2n*D2*det*det*mech
      if(adj)assert(W.slice(0,23).every(x=>x===0n),"unrestricted geometry")
      else for(let i=0;i<23;i++)bias-=2n*box[i]*(W[i]>0n?W[i]:-W[i])
      const price=(i,j)=>{
        const q=23+3*i,v=delta[i][j]
        count.eval++
        return 2n*(W[q]*v[0]+W[q+1]*v[1]+W[q+2]*v[2])
      }
      for(let i=0;i<6;i++)if(i!==k){
        if(Array.isArray(flexible)?flexible.includes(i):i===flexible){
          const domain=domains[i]
          let best=price(i,domain[0])
          for(let j=1;j<domain.length;j++){
            const v=price(i,domain[j]);if(v<best)best=v
          }
          bias+=best
        }else bias+=price(i,forced[i]??fixed[i])
      }
      for(let i=0;i<labels.length;i++){
        const score=bias+price(k,labels[i])
        if(current[i]===null||score>current[i])current[i]=score
      }
      count.planes++
    }
    const possible=[]
    let closest=null
    for(let i=0;i<labels.length;i++){
      const s=current[i]
      if(s===null||s<threshold)possible.push([labels[i],s===null?null:value(s)])
      else if(closest===null||s<closest)closest=s
    }
    return {possible,closest}
  }
  if(archive.order){
    const {order,saved}=archive
    const encode=obj=>order.map(h=>obj[h]??-1).join("/")
    const nodes=new Map(saved.map(n=>[encode(n.prefix),n]))
    const pending=[{}],missing=[],eligible=[],groups=[]
    assert(order.length>0 && new Set(order).size===order.length && order.every(k=>k>=0&&k<=5),"order")
    let excluded=0n,least=null
    while(pending.length){
      const prefix=pending.shift(),depth=Object.keys(prefix).length
      const saved=nodes.get(encode(prefix)),k=order[depth],flex=order.slice(depth+1)
      if(!saved){missing.push(prefix);continue}
      assert(saved.lens===k,"order mismatch")
      const r=supports(saved.planes,k,flex,prefix)
      groups.push({prefix,lens:k,count:r.possible.length,values:r.possible,
        margin:r.closest===null?null:value(r.closest-threshold)})
      if(r.closest!==null&&(least===null||r.closest<least))least=r.closest
      excluded+=BigInt(domains[k].length-r.possible.length)*size(flex)
      for(const [j,bound] of r.possible){
        const child={...prefix,[k]:j}
        if(flex.length)pending.push(child)
        else{
          const choices=fixed.map((old,i)=>child[i]??old)
          eligible.push({ids:choices,names:choices.map(i=>names[i]),bound})
        }
      }
    }
    if(!missing.length)assert(excluded+BigInt(eligible.length)===size(order),"tree count")
    return {order,total:pack(size(order)),domainSizes:domains.map(z=>z.length),radius,threshold:value(threshold),units:String(den),
      det:String(det),complete:!missing.length,unresolved:eligible,missing,groups,
      count,excludedAtLeast:pack(excluded),least:least===null?null:value(least)}
  }
  const groups=[],union=new Map()
  let exclusions=0
  for(const item of archive.groups){
    const {h,first,phases}=item
    const a=supports(first,4,h,{})
    const list=[],miss=[]
    let minimum=a.closest
    for(const [j] of a.possible){
      const next=phases.find(s=>s.j===j)
      if(!next){miss.push(j);continue}
      const b=supports(next.second,h,-1,{4:j})
      for(const [k,f] of b.possible){
        const alt=fixed.slice()
        alt[4]=j;alt[h]=k
        list.push([k,j,f])
        union.set(alt.join(","),{ids:alt,names:alt.map(i=>names[i])})
      }
      if(b.closest!==null&&(minimum===null||b.closest<minimum))minimum=b.closest
    }
    groups.push({h,activeSpectra:a.possible,missing:miss,unresolved:list,
      lower:minimum===null?null:value(minimum),integerMargin:minimum===null?null:String(minimum-threshold)})
    exclusions+=L*L-list.length-miss.length*L
  }
  assert(groups.length===5&&new Set(groups.map(g=>g.h)).size===5,"missing group")
  const complete=groups.every(g=>g.missing.length===0)
  const total=L*(1+5*(L-1))
  return {threshold:value(threshold),thresholdScaled:String(threshold),units:String(den),det:String(det),
      box:adj?null:box.map(v=>Number(v)/base),total,complete,count,groups,
      unresolved:Array.from(union.values()),excludedAtLeast:complete?total-union.size:null,
      duplicateCountedExclusions:exclusions}
}





