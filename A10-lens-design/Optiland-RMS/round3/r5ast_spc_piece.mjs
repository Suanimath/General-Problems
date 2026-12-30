// Conditional geometry minimization in a Lagrangian SQP model.
// The geometry block must be positive definite. The reduced material block
// is allowed to be indefinite. A dual working set enforces every clearance.
function sensitivity(data,input,options={}){
  const {abs,max,min,sqrt}=Math
  const range=n=>Array.from({length:n},(_,i)=>i)
  const Z=range(23),U=range(18),C=range(37),X=range(41)
  const beta=options.beta??1
  const {A,margin:s,grad0:g}=data
  const T=data.T.map((row,i)=>row.map((z,j)=>beta*z+(1-beta)*data.H[i][j]))
  const dot=(x,y)=>{let r=0;for(let j=0;j<x.length;j++)r+=x[j]*y[j];return r}
  const sup=v=>max(...v.map(abs))
  function chol(M){
    const n=M.length,L=range(n).map(()=>new Float64Array(n))
    let minimum=Infinity
    for(let i=0;i<n;i++)for(let j=0;j<=i;j++){
      let x=M[i][j]
      for(let k=0;k<j;k++)x-=L[i][k]*L[j][k]
      if(i===j){if(!(x>0))throw Error("nonpositive pivot");minimum=min(minimum,x);L[i][j]=sqrt(x)}
      else L[i][j]=x/L[j][j]
    }
    function solve(a){
      const x=a.slice()
      for(let i=0;i<n;i++){
        let r=a[i]
        for(let k=0;k<i;k++)r-=L[i][k]*x[k]
        x[i]=r/L[i][i]
      }
      for(let j=n-1;j>=0;j--){
        let r=x[j]
        for(let k=j+1;k<n;k++)r-=L[k][j]*x[k]
        x[j]=r/L[j][j]
      }
      return x
    }
    return {solve,minimum}
  }
  const fact=chol(Z.map(i=>T[i].slice(0,23)))
  const M=Z.map(i=>T[i].slice(0,23))
  function back(b){
    let x=fact.solve(b)
    for(let k=0;k<1;k++){
      const u=fact.solve(Z.map(i=>b[i]-dot(M[i],x)))
      x=x.map((v,i)=>v+u[i])
    }
    return x
  }
  const W=A.map(row=>back(row.slice(0,23)))
  const scale=C.map(i=>1/sqrt(max(1e-21,dot(W[i],A[i]))))
  const S=C.map(i=>C.map(j=>.5*(dot(W[i],A[j])+dot(W[j],A[i]))*scale[i]*scale[j]))
  const initial=back(Z.map(i=>-g[i]))
  const B=U.map(j=>back(Z.map(i=>-T[i][23+j])))
  const S0=C.map(i=>s[i]+dot(initial,A[i]))
  const D=C.map(i=>U.map(j=>A[i][23+j]+dot(B[j],A[i])))
  const unrel=U.map(i=>g[23+i]+dot(initial,T[23+i]))
  const reduced=U.map(i=>U.map(j=>T[23+i][23+j]+dot(B[j],T[23+i])))
  const p0=data.guard.init+.5*dot(initial,g)
  const counts={solves:0,active:0,retries:0,fallback:0,nonconverged:0,lines:0}
  const cache=new Map()
  function system(active){
    active=active.slice()
    const key=active.join("/")
    if(cache.has(key))return cache.get(key)
    const m=active.map(i=>active.map(j=>S[i][j]))
    let r
    try{r=chol(m)}
    catch(error){
      counts.fallback++
      r=chol(m.map((row,i)=>row.map((q,j)=>q+(i===j?1e-13:0))))
    }
    const solve=b=>r.solve(active.map(i=>-b[i]*scale[i])).map((t,k)=>t*scale[active[k]])
    cache.set(key,solve);return solve
  }
  function workSet(b){
    counts.solves++
    const active=[],lambda=[]
    let ok=false
    for(let t=0;t<48;t++){
      counts.active++
      let violation=-1.e-11,h=-1
      for(let i=0;i<37;i++)if(!active.includes(i)){
        let q=b[i]*scale[i]
        for(let j=0;j<active.length;j++){
          const k=active[j]
          q+=S[i][k]*lambda[j]/scale[k]
        }
        if(q<violation){h=i;violation=q}
      }
      if(h<0){ok=true;break}
      active.push(h);lambda.push(0)
      for(let t=0;t<40;t++){
        const z=system(active)(b)
        let ratio=1,lose=-1
        for(let j=0;j<active.length;j++)if(z[j]<=0){
          const a=lambda[j]<=0?0:lambda[j]/(lambda[j]-z[j])
          if(a<ratio){ratio=a;lose=j}
        }
        for(let j=0;j<active.length;j++)lambda[j]+=ratio*(z[j]-lambda[j])
        if(lose<0)break
        counts.retries++
        active.splice(lose,1);lambda.splice(lose,1)
        if(!active.length)break
      }
    }
    if(!ok)counts.nonconverged++
    return {active,lambda,ok}
  }
  const value=(u,b,active,lambda)=>{
    let r=p0+dot(u,unrel)
    for(let i=0;i<18;i++)if(u[i]!==0)r+=.5*u[i]*dot(u,reduced[i])
    for(let j=0;j<active.length;j++)r-=.5*b[active[j]]*lambda[j]
    return r
  }
  // Re-solve candidate active sets in the original bordered system. This
  // avoids cancellation when two large free geometry responses nearly agree.
  const kCache=new Map()
  function kkt(active){
    const key=active.join("/")
    if(kCache.has(key))return kCache.get(key)
    const a=active.slice(),n=23+a.length
    const rows=Z.map(i=>[...M[i],...a.map(h=>-A[h][i])])
    for(const h of a)rows.push([...Z.map(j=>-A[h][j]),...a.map(()=>0)])
    const K=rows.map(x=>x.slice()),swaps=[]
    for(let j=0;j<n;j++){
      let p=j
      for(let i=j+1;i<n;i++)if(abs(K[i][j])>abs(K[p][j]))p=i
      if(abs(K[p][j])<1e-17)throw Error("dependent contacts")
      if(j!==p){let v=K[j];K[j]=K[p];K[p]=v}
      swaps.push(p)
      for(let i=j+1;i<n;i++){
        const d=K[i][j]/K[j][j]
        K[i][j]=d
        for(let q=j+1;q<n;q++)K[i][q]-=d*K[j][q]
      }
    }
    const solve=b=>{
      const x=b.slice()
      for(let i=0;i<n;i++)if(swaps[i]!==i){let t=x[i];x[i]=x[swaps[i]];x[swaps[i]]=t}
      for(let i=0;i<n;i++)for(let j=0;j<i;j++)x[i]-=K[i][j]*x[j]
      for(let i=n-1;i>=0;i--){
        for(let j=i+1;j<n;j++)x[i]-=K[i][j]*x[j]
        x[i]/=K[i][i]
      }
      return x
    }
    const lift=(u,w)=>{
      const b=Z.map(i=>-w*g[i]-dot(u,T[i].slice(23)))
      for(const h of a)b.push(w*s[h]+dot(u,A[h].slice(23)))
      const x=solve(b),d=solve(b.map((v,j)=>v-dot(x,rows[j])))
      for(let j=0;j<n;j++)x[j]+=d[j]
      return {z:x.slice(0,23),lambda:x.slice(23)}
    }
    kCache.set(key,lift)
    return lift
  }
  function result(u,full=false){
    const b=C.map(i=>S0[i]+dot(D[i],u))
    const w=workSet(b),active=w.active
    const fast=value(u,b,active,w.lambda)
    if(!full)return {active,ok:w.ok,price:fast}
    let z,lambda,ok=false
    for(let it=0;it<16;it++){
      const t=kkt(active)(u,1)
      z=t.z;lambda=t.lambda
      const lowest=min(0,...lambda)
      if(lowest<-1e-12){active.splice(lambda.indexOf(lowest),1);continue}
      const tmp=[...z,...u],extra=C.map(i=>active.includes(i)?1:s[i]+dot(tmp,A[i]))
      const violation=min(...extra)
      if(violation<-1e-11){active.push(extra.indexOf(violation));continue}
      ok=true;break
    }
    if(!ok)throw Error("bordered solve did not stabilize")
    const price=value(u,b,active,lambda)
    const x=[...z,...u]
    const gradient=X.map(j=>g[j]+dot(x,T[j])-dot(lambda,active.map(h=>A[h][j])))
    const slack=C.map(i=>s[i]+dot(x,A[i]))
    const physical=data.guard.init+dot(g,x)+.5*dot(T.map(t=>dot(t,x)),x)
    const err={primal:min(...slack),dual:min(0,...lambda),complementarity:sup([0,...lambda.map((q,j)=>q*slack[active[j]])]),
      lag:sup(gradient.slice(0,23)),identity:abs(physical-price)}
    return {active,lambda,ok,price:physical,fast,slack,gradient:gradient.slice(23),z,err}
  }
  function line(x,y){
    counts.lines++
    const v=x.map((t,i)=>y[i]-t)
    const at=t=>x.map((a,i)=>a+t*v[i])
    const segments=[]
    let a=0,best=Infinity,opt,previous=[]
    for(let q=0;q<64&&a<1-1e-12;q++){
      const probe=min(1,a+1e-6),t=result(at(probe),true)
      const {active,lambda}=t
      if(!t.ok)break
      const {z:dz,lambda:lm}=kkt(active)(v,0)
      const dx=[...dz,...v],dd=dot(dx,T.map(r=>dot(dx,r)))
      const slope=dot(t.gradient,v),curvature=dd
      const ds=C.map(i=>dot(dx,A[i]))
      let bnd=1,change=null
      for(const i of C)if(!active.includes(i)&&ds[i]<0){
        const z=probe-t.slack[i]/ds[i]
        if(z<bnd&&z>a+1e-11){bnd=z;change=["enter",i]}
      }
      for(let j=0;j<active.length;j++)if(lm[j]<0){
        const z=probe-lambda[j]/lm[j]
        if(z<bnd&&z>a+1e-11){bnd=z;change=["release",active[j]]}
      }
      const local=u=>t.price+(u-probe)*(slope+.5*(u-probe)*dd)
      const arg=dd>0?max(a,min(bnd,probe-slope/dd)):(local(a)<local(bnd)?a:bnd)
      const minimum=local(arg)
      if(minimum<best){best=minimum;opt=arg}
      const events=active.filter(j=>!previous.includes(j)).map(j=>["enter",j])
      previous.filter(j=>!active.includes(j)).forEach(j=>events.push(["release",j]))
      previous=active
      segments.push({a,end:bnd,active,start:local(a),stop:local(bnd),slope:slope+(a-probe)*dd,
         curvature,arg,minimum,events,change,err:t.err})
      a=bnd
    }
    const final=opt===undefined?null:result(at(opt),true)
    return {segments,complete:a>=1-1e-12,alpha:opt,minimum:best,final}
  }
  const all={...input.glass,...input.catalog.new},G=Object.values(all),names=Object.keys(all)
  const real=new Map()
  G.forEach((v,k)=>{const p=v.join("/");if(!input.excluded[names[k]]&&!real.has(p))real.set(p,k)})
  const cat=Array.from(real.values())
  if(cat.length!==1501)throw Error("catalogue")
  const zero=U.map(()=>0)
  const profiles=data.mat.map(n=>G.map(v=>{
    const [f,d,c]=v.map((u,j)=>u-n[j]),m=data.unit
    return [d/m[0],(f-c)/m[1],(.3*f+.7*c-d)/m[2]]
  }))
  const encode=goals=>{
    const u=zero.slice()
    for(const [j,k,t=1]of goals)profiles[j][k].forEach((w,l)=>u[3*j+l]+=w*t)
    return u
  }
  function local(u,w=null){
    const z=w||result(u,true),active=z.active.slice(),solve=kkt(active)
    const columns=U.map(i=>solve(U.map(j=>+(i===j)),0))
    const Q=U.map(i=>U.map(j=>T[23+i][23+j]+dot(columns[j].z,T[23+i])-dot(columns[j].lambda,active.map(h=>A[h][23+i]))))
    return U.map(i=>U.map(j=>.5*(Q[i][j]+Q[j][i])))
  }
  return {beta,minimum:fact.minimum,p0,unrel,reduced,result,line,encode,profiles,counts,cat,zero,G,names,local}
}





