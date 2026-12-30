// Second fundamental form of the active-contact lift to optical residuals.
// Run as the project callback for runSPC(input,{action:"linear",project,arm}).
// The sampled material curves need not stay feasible. Only predictor shapes
// are returned. Every selected endpoint must be separately re-optimized.
function normalLift(model,{sample,solve,rows,dot,input,arm={}}){
  const {abs,max,min,sqrt}=Math
  const range=n=>Array.from({length:n},(_,i)=>i)
  const G=range(23),X=range(41),U=range(18),rowsIndex=range(rows.length)
  const {H,A,g,mat}=model
  const eligible=arm.active||model.active
  const dual=eligible.map(i=>model.mu[model.active.indexOf(i)]||0)
  const damping=arm.damping??1e-6
  const P=eligible.map(i=>A[i].slice(0,23))
  const K=G.map(i=>[...G.map(j=>H[i][j]+(i===j?damping:0)),...P.map(row=>row[i])])
  for(const v of P)K.push([...v,...P.map(()=>0)])
  const zero=X.map(()=>0),init=sample(zero,!!arm.jet)
  const a=range(A.length)
  const residual=init.residual,base=dot(residual,residual)/2
  const norm=v=>sqrt(dot(v,v))
  const sup=v=>max(...v.map(abs))
  const J=rows.map(row=>row.slice(1))
  const coordRows=G.map(i=>J.map(r=>r[i]))
  const units=arm.units||[.002,.0001,.00001]
  const tags=[],columns=[],velocities=[],diagnostics=[],frames=[]
  function project(v,s){
    const t=solve(K,[...coordRows.map(r=>-dot(v,r)),...eligible.map(j=>-s[j])]).slice(0,23)
    const image=v.map((x,j)=>x+dot(t,J[j]))
    const slack=s.map((x,j)=>x+dot(t,A[j]))
    return {image,slack,t}
  }
  function include(pair,raw,n,meta={}){
    let {image,slack,t}=project(raw.image,raw.slack)
    if(pair.length===1&&arm.lag){
      t=arm.lag[pair[0]]
      image=raw.image.map((v,i)=>v+dot(t,J[i]))
      slack=raw.slack.map((v,i)=>v+dot(t,A[i]))
    }
    const dx=[...t,...n]
    tags.push(pair)
    columns.push({image,slack,dx})
    const obj=dot(residual,image)
    const expected=dot(residual,raw.image)-dot(dual,eligible.map(j=>raw.slack[j]))
    diagnostics.push({pair,rms:norm(image),margin:sup(eligible.map(i=>slack[i])),
       maxPower:sup(t.slice(0,11)),maxLength:sup(t.slice(11,22)),obj,expected,...meta})
    return dx
  }
  for(const l of U){
    const nn=U.map(()=>0),k=Math.floor(l/3),j=l%3
    const d=[[1,1,1],[.7,0,-.3],[1,0,1]][j]
    d.forEach((v,j0)=>nn[3*k+j0]=v*units[j])
    const col=[...G.map(()=>0),...nn]
    const raw={image:J.map(r=>dot(col,r)),slack:A.map(r=>dot(col,r))}
    const dx=include([l],raw,nn)
    velocities.push(dx)
  }
  function difference(dx,scale){
    const x=dx.map(v=>v*scale)
    const plus=sample(x),minus=sample(x.map(q=>-q))
    const pair=(z,j)=>[(plus[z][j]-minus[z][j])/(2*scale),
             (.5*plus[z][j]+.5*minus[z][j]-init[z][j])/(scale**2)]
    const im=rowsIndex.map(i=>pair("residual",i)),sl=a.map(i=>pair("margin",i))
    const image=im.map(p=>p[1]),slack=sl.map(p=>p[1])
    const first=sqrt(im.reduce((sum,[v],i)=>sum+(v-dot(J[i],dx))**2,0))
    const firstSlack=max(...sl.map(([v],i)=>abs(v-dot(A[i],dx))))
    const invalid=plus.hinge+minus.hinge
    return {image,slack,first,firstSlack,invalid,scale}
  }
  function quadratic(dx){
    let h=arm.step||1
    h=min(h,.025/max(1e-18,sup(dx.slice(0,11))),.08/max(1.e-18,sup(dx.slice(11,22))))
    const q=difference(dx,h)
    const meta={first:q.first,firstSlack:q.firstSlack,invalid:q.invalid,h}
    if(!arm.richardson)return {q,meta}
    const p=difference(dx,h/2)
    const di=p.image.map((x,j)=>x-q.image[j]),ds=p.slack.map((x,j)=>x-q.slack[j])
    meta.halfFirst=p.first;meta.halfSlack=p.firstSlack
    meta.halfError=norm(di);meta.halfCurvature=norm(p.image)
    meta.halfConstraint=sup(ds)
    meta.halfInvalid=p.invalid
    return {q:{image:p.image.map((x,j)=>x+di[j]/3),slack:p.slack.map((x,j)=>x+ds[j]/3)},meta}
  }
  const wanted=arm.axes||U
  let jetCheck
  if(arm.jet){
    const jets=arm.jet(wanted.map(i=>velocities[i]),init)
    jetCheck=jets.check
    const first=jets.first.map((c,k)=>{
      const dx=velocities[wanted[k]]
      return {image:norm(c.image.map((q,i)=>q-dot(dx,J[i]))),
        slack:sup(c.slack.map((q,i)=>q-dot(dx,A[i])))}
    })
    jetCheck.first=first
    for(const {pair:[a,b],image,slack} of jets.second){
      const i=wanted[a],j=wanted[b],x=Math.floor(i/3),y=Math.floor(j/3)
      if(x!==y&&!arm.cross?.some(([k,l])=>k===x&&l===y)&&!arm.all)continue
      include([i,j],{image,slack},U.map(()=>0))
    }
  }else{
  for(const i of wanted){
    const {q,meta}=quadratic(velocities[i])
    frames[i]=q
    include([i,i],q,U.map(()=>0),meta)
  }
  for(const i of wanted)for(const j of wanted)if(i<j){
    const a=Math.floor(i/3),b=Math.floor(j/3)
    if(a!==b&&!arm.cross?.some(([k,l])=>k===a&&l===b)&&!arm.all)continue
    const {q,meta}=quadratic(X.map(t=>velocities[i][t]+velocities[j][t]))
    const raw={image:q.image.map((v,k)=>v-frames[i].image[k]-frames[j].image[k]),
                slack:q.slack.map((v,k)=>v-frames[i].slack[k]-frames[j].slack[k])}
    include([i,j],raw,U.map(()=>0),meta)
  }
  }
  const Q=columns.map((c,i)=>columns.slice(0,i+1).map(x=>dot(c.image,x.image)))
  const L=columns.map(c=>dot(c.image,residual))
  return {base,units,mat,names:model.names,tags,Q,L,jetCheck,diagnostics,margin:init.margin,
    slack:columns.map(c=>c.slack),shape:columns.map(c=>c.dx.slice(0,23)),
    anchorCheck:{rows:rows.length,scoreGap:base-model.value,
      residual:sup(rows.map((r,i)=>r[0]-residual[i])),
      margin:sup(init.margin.map((v,i)=>v-model.margin[i])),
      kkt:sup(G.map(i=>g[i]-dot(dual,P.map(row=>row[i]))))}}
}


