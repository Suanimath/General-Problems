// Finite-sample supporting hyperplanes of a linearized common-detector problem.
// Input d is runs/r5ast_v8LinEnd.json.data[0] or runs/r5ast_v8LinInit.json.data[0].
// input contains glass, excluded, catalog as in r5ast_spc_v8.mjs.
function conditional(d,input,options={}){
  const {abs,max,min,sqrt}=Math
  const all={...input.glass,...input.catalog.new},G=Object.values(all),names=Object.keys(all)
  const excluded=new Set(Object.keys(input.excluded)),unique=new Map()
  for(let i=0;i<G.length;i++)if(!excluded.has(names[i])&&!unique.has(G[i].join("/")))unique.set(G[i].join("/"),i)
  const cat=Array.from(unique.values())
  const {mat,H,A,g,margin}=d
  function dot(x,y){let s=0;for(let j=0;j<x.length;j++)s+=x[j]*y[j];return s}
  const range=n=>Array.from({length:n},(_,i)=>i)
  const ix=range(g.length), il=range(6), geom=range(23),spec=range(3)
  const radius=options.radius,ids=input.source.trials[0].anchor.q.ids
  const domains=il.map(k=>{
    if(options.labels?.[k]){
      const list=options.labels[k]
      if(!list.length||new Set(list).size!==list.length||list.some(i=>!cat.includes(i)))throw Error("labels")
      return list
    }
    if(radius?.[k]==null)return cat
    const tol=Math.round(1e12*radius[k]),origin=G[ids[k]].map(x=>Math.round(1e12*x))
    return cat.filter(j=>G[j].every((x,i)=>Math.abs(Math.round(x*1e12)-origin[i])<=tol))
  })
  const box=geom.map(i=>i<11?(options.dv??2):i===22?12:(options.dx??12)),L=options.lens??4
  const col=k=>[23+3*k,24+3*k,25+3*k]
  const normalize=n=>[n[1],50*(n[0]-n[2]),1350*(.3*n[0]+.7*n[2]-n[1])]
  const fixedCol=col(L),allowed=options.allowed||il.filter(k=>k!==L)
  const unknown=ix.filter(i=>i<23||allowed.includes(Math.floor((i-23)/3)))
  const locked={}
  for(const k of il)if(!allowed.includes(k)&&k!==L){
    const j=options.forced?.[k]??cat.find(p=>G[p].every((v,i)=>v===mat[k][i]))
    if(j===undefined)throw Error("required continuous material cannot be fixed here")
    locked[k]=j
  }
  function cholesky(M){
    const n=M.length,R=range(n).map(()=>new Float64Array(n))
    let pivot=Infinity
    for(let i=0;i<n;i++){
      for(let j=0;j<=i;j++){
        let x=M[i][j]
        for(let k=0;k<j;k++)x-=R[i][k]*R[j][k]
        if(i===j){if(!(x>0))throw Error("nonpositive "+x+" pivot "+i);pivot=min(pivot,x);R[i][j]=sqrt(x)}
        else R[i][j]=x/R[j][j]
      }
    }
    function solve(b){
      const x=Array.from(b)
      for(let i=0;i<n;i++){
        let s=x[i]
        for(let k=0;k<i;k++)s-=R[i][k]*x[k]
        x[i]=s/R[i][i]
      }
      for(let i=n-1;i>=0;i--){
        let s=x[i]
        for(let k=i+1;k<n;k++)s-=R[k][i]*x[k]
        x[i]=s/R[i][i]
      }
      return x
    }
    return {solve,pivot}
  }
  // The unconstrained stationary solve supplies witnesses only. A small
  // regularizer here changes the tightness of the bound, not its formula.
  const lambda=options.ridge??1.e-10
  const M=unknown.map(i=>unknown.map(j=>H[i][j]+(i===j?lambda*(i<23?1:1.e4):0)))
  const {solve,pivot}=cholesky(M)
  function lift(q){
    const y=ix.map(()=>0)
    unknown.forEach((j,i)=>y[j]=q[i])
    return y
  }
  function refined(b){
    let x=lift(solve(b))
    for(let k=0;k<(options.refine??2);k++){
      const z=unknown.map((i,j)=>b[j]-dot(H[i],x))
      const correction=solve(z)
      unknown.forEach((j,i)=>x[j]+=correction[i])
    }
    return x
  }
  const force=ix.map(()=>0)
  for(const k of il)if(locked[k]!==undefined)for(const j of spec)force[23+3*k+j]=G[locked[k]][j]-mat[k][j]
  const u0=refined(unknown.map(i=>-g[i]-dot(H[i],force))).map((v,i)=>v+force[i])
  const U=fixedCol.map((h,k)=>{
    const r=refined(unknown.map(i=>-H[i][h]))
    r[h]=1
    return r
  })
  const witness=dn=>ix.map(i=>u0[i]+dn[0]*U[0][i]+dn[1]*U[1][i]+dn[2]*U[2][i])
  // Bound a minimum over arbitrary real-catalogue choices. Fixed is a map
  // from the zero-based element index to its immutable catalogue index.
  function bound(u,mu,active,fixed){
    const Hu=H.map(q=>dot(q,u))
    const grad=Hu.map((p,i)=>p+g[i])
    let value=d.value-.5*dot(u,Hu)
    let dual=0
    for(let j=0;j<active.length;j++){
      const h=active[j],m=max(0,mu[j])
      if(h.index===undefined)continue // Glass supports are evaluated exactly below.
      value-=m*margin[h.index]
      for(let i=0;i<grad.length;i++)grad[i]-=m*A[h.index][i]
      dual+=m
    }
    const geoLoss=geom.reduce((s,j)=>s+box[j]*abs(grad[j]),0)
    value-=geoLoss
    const picks=[]
    let penalty=0
    for(let k=0;k<6;k++){
      const offset=23+3*k
      const a=grad[offset],b=grad[offset+1],c=grad[offset+2]
      let v=Infinity,j=-1
      for(const q of fixed[k]===undefined?domains[k]:[fixed[k]]){
        const t=G[q],r=a*(t[0]-mat[k][0])+b*(t[1]-mat[k][1])+c*(t[2]-mat[k][2])
        if(r<v){v=r;j=q}
      }
      if(fixed[k]===undefined)penalty+=v
      value+=v;picks.push(j)
    }
    const primal=d.value+dot(u,g)+.5*dot(u,Hu)
    return {value,primal,picks,geoLoss,penalty,dual,normal:fixedCol.map(i=>grad[i])}
  }
  // New rows implement further valid inequalities, such as a convex-hull
  // face. Every final certificate is recomputed using only real supports.
  const constraints=[]
  function add(row,bias,index){
    const w=refined(unknown.map(i=>row[i]))
    const diag=dot(w,row)
    if(diag>1e-25){
      const norm=1/sqrt(diag)
      constraints.push({row,w,diag,norm,bias,index})
    }
  }
  if(options.mechanical!==false)A.forEach((q,i)=>add(q,margin[i],i))
  const hullInfo={}
  if(options.hull){
    const sets=Array.from(new Set(allowed.map(k=>domains[k])))
    for(const labels of sets){
    if(labels.length<4)continue
    const pts=labels.map(i=>normalize(G[i]))
    const sub=(u,v)=>u.map((h,i)=>h-v[i])
    const cross=(x,y)=>[x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]]
    function far(fn){
      let idx=-1,v=-Infinity
      for(let i=0;i<pts.length;i++){const r=fn(pts[i]);if(r>v){v=r;idx=i}}
      return idx
    }
    const i=far(p=>p[0]),j=far(p=>-p[0]),v=sub(pts[i],pts[j])
    const k=far(p=>Math.hypot(...cross(v,sub(p,pts[j])))),f=cross(v,sub(pts[k],pts[j]))
    const l=far(p=>abs(dot(f,sub(p,pts[j])))),tetra=[i,j,k,l]
    const center=spec.map(j=>tetra.reduce((v,k)=>v+pts[k][j]*.25,0))
    function triangle(i,j,k){
      let n=cross(sub(pts[j],pts[i]),sub(pts[k],pts[i]))
      const norm=Math.hypot(...n)
      if(norm<1.e-15)throw Error("degenerate")
      const orientation=dot(n,sub(center,pts[i]))<=0?1:-1
      n=n.map(r=>r*orientation/norm)
      return {a:[i,j,k],n,d:dot(n,pts[i])}
    }
    let faces=tetra.map(h=>triangle(...tetra.filter(z=>z!==h)))
    for(let t=0;t<pts.length;t++){
      const keep=[],edges=new Map()
      for(const h of faces){
        if(dot(h.n,pts[t])-h.d<=1.e-11){keep.push(h);continue}
        for(let j=0;j<3;j++){
          const i=h.a[j],k=h.a[(j+1)%3],p=min(i,k)*pts.length+max(i,k)
          if(edges.has(p))edges.delete(p);else edges.set(p,[i,k])
        }
      }
      for(const e of edges.values())keep.push(triangle(e[0],e[1],t))
      faces=keep
    }
    let error=0
    const obj=[]
    for(const f of faces){
      const [u,v,w]=f.n.map(x=>-x)
      const normal=[50*v+405*w,u-1350*w,-50*v+945*w]
      let support=Infinity
      for(const p of labels)support=min(support,dot(normal,G[p]))
      error=max(error,abs(support+f.d))
      // The support is recomputed over the full set for every direction.
      // Even an incomplete collection of these inequalities remains valid.
      obj.push({normal,support})
      for(const k of allowed)if(domains[k]===labels){
        const r=ix.map(()=>0)
        spec.forEach(j=>r[23+k*3+j]=normal[j])
        add(r,dot(normal,mat[k])-support+1e-11)
      }
    }
    Object.assign(hullInfo,{count:obj.length,error})
    }
  }
  if(options.box){
    for(const i of geom)for(const s of [-1,1]){
      const v=ix.map(()=>0);v[i]=s;add(v,box[i])
    }
  }
  const stats={attempts:0,completed:0,iterations:0,failures:0}
  function activeSet(start){
    stats.attempts++
    let u=start.slice(),indices=[],mu=[]
    const visit=new Set()
    for(let it=0;it<90;it++){
      stats.iterations++
      const key=indices.slice().sort((a,b)=>a-b).join("/")
      if(visit.has(key))break
      visit.add(key)
      let j=-1,delta=-1e-11
      for(let i=0;i<constraints.length;i++){
        const c=constraints[i],r=(dot(c.row,u)+c.bias)*c.norm
        if(r<delta&&!indices.includes(i)){delta=r;j=i}
      }
      if(j<0){stats.completed++;break}
      indices.push(j);mu.push(0)
      let found=false
      for(let loop=0;loop<50;loop++){
        const active=indices.map(i=>constraints[i])
        const b=active.map(a=>-(dot(a.row,start)+a.bias)*a.norm)
        const S=active.map((a,i)=>active.map((c,j)=>.5*(dot(a.row,c.w)+dot(a.w,c.row))*a.norm*c.norm+(i===j?1.e-10:0)))
        let y
        try{y=cholesky(S).solve(b).map((v,i)=>v*active[i].norm)}
        catch(e){break}
        let loss=Infinity,drop=-1
        for(let i=0;i<y.length;i++)if(y[i]<=0){
          const ratio=mu[i]<=0?0:mu[i]/(mu[i]-y[i])
          if(ratio<loss){loss=ratio;drop=i}
        }
        if(drop<0){mu=y;found=true;break}
        mu=mu.map((v,i)=>v+loss*(y[i]-v))
        indices.splice(drop,1);mu.splice(drop,1)
        if(!indices.length)break
      }
      if(!found){stats.failures++;break}
      u=start.slice()
      for(let i=0;i<indices.length;i++){
        const z=constraints[indices[i]].w
        for(let j=0;j<z.length;j++)u[j]+=mu[i]*z[j]
      }
    }
    return {u,active:indices.map(i=>constraints[i]),mu}
  }
  const limit=options.threshold??(.5*.1626989366592467**2)
  const universe=options.subset||domains[L]
  const plane=universe.map(j=>({j,value:-1.e200,label:-1}))
  const used=new Set(),samples=[]
  let diagonal=[]
  for(let step=0;step<(options.probes??universe.length);step++){
    let j
    if(!options.probes)j=universe[step]
    else if(options.seeds&&step<options.seeds.length)j=options.seeds[step]
    else{
      let best=limit+1.e-7
      for(const p of plane)if(p.value<best&&!used.has(p.j)){j=p.j;best=p.value}
      if(j===undefined)break
    }
    used.add(j)
    const dn=spec.map(k=>G[j][k]-mat[L][k])
    const {u,active,mu}=activeSet(witness(dn))
    const e=bound(u,mu,active,{...locked,[L]:j})
    const item={...e,j,active:active.map(c=>c.index??-1)}
    diagonal.push(item)
    for(const p of plane){
      const value=e.value+dot(e.normal,spec.map(i=>G[p.j][i]-G[j][i]))
      if(value>p.value){p.value=value;p.label=step}
    }
    samples.push({j,u,mu,indices:active.map(c=>c.index??-1),value:e.value,
        primal:e.primal,normal:e.normal,geoLoss:e.geoLoss,penalty:e.penalty})
  }
  const cells=options.probes?plane:diagonal
  cells.sort((a,b)=>a.value-b.value)
  const possible=cells.filter(row=>row.value<limit+1.e-8)
  const best=cells.slice(0,options.keep||15).map(row=>({...row,name:names[row.j]}))
  return {L,allowed,domainSizes:domains.map(x=>x.length),lambda,pivot,box,limit,stats,hullInfo,samples:options.probes?samples:[],n:cells.length,nPossible:possible.length,best,
     possible:possible.map(t=>t.j),values:cells.map(t=>[t.j,t.value,options.probes?t.label:t.primal])}
}





