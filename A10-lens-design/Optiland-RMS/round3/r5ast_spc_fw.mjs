// Product of six convex catalogue hulls. Each iterate is represented as an
// explicit convex mixture, so the point can be reconstructed without a hull
// tolerance. Geometry and the contact sequence are eliminated by sensitivity().
function exchanged(oracle,input,settings={}){
  const {abs,min,max,sqrt}=Math
  const {profiles,cat,result,encode,line,local}=oracle
  const range=n=>Array.from({length:n},(_,i)=>i)
  const lenses=range(6),coords=range(18),axes=range(3)
  const dot=(a,b)=>{let r=0;for(let k=0;k<a.length;k++)r+=a[k]*b[k];return r}
  const ids=input.source.trials[0].anchor.q.ids
  const allowed=lenses.map(k=>{
    const forced=settings.fixed?.[k]
    if(forced!=null)return [forced]
    const bounds=settings.width||[Infinity,Infinity,Infinity]
    return cat.filter(j=>profiles[k][j].every((v,l)=>abs(v)<=bounds[l])||j===ids[k])
  })
  function normalize(atoms){
    const good=atoms.filter(([j,w])=>w>1e-10)
    const total=good.reduce((s,[j,w])=>s+w,0)
    if(!(total>0&&abs(total-1)<1e-6))throw Error("weights")
    return good.map(([i,w])=>[i,w/total])
  }
  function represented(q){
    const targets=[]
    q.forEach((list,k)=>list.forEach(([j,w])=>targets.push([k,j,w])))
    return encode(targets)
  }
  const initial=lenses.map(k=>settings.fixed?.[k]!=null?[[settings.fixed[k],1]]:
      settings.start?.[k]?normalize(settings.start[k]):[[ids[k],1]])
  initial.forEach((r,k)=>r.forEach(([j,w])=>{if(!allowed[k].includes(j)||!cat.includes(j))throw Error("catalogue restriction")}))
  let x=initial,u=represented(x),p=result(u,true)
  const history=[],failed=[],counter={atoms:0,steps:0}
  function addAtom(q,k,j,w){
    let t=q[k].find(t=>t[0]===j)
    if(!t){t=[j,0];q[k].push(t)}
    t[1]+=w
  }
  function symmetricSolve(Q,b,damp){
    const n=b.length,F=range(n).map(()=>new Float64Array(n))
    for(let i=0;i<n;i++)for(let j=0;j<=i;j++){
      let t=Q[i][j]+(i===j?damp:0)
      for(let k=0;k<j;k++)t-=F[i][k]*F[j][k]
      if(i===j){if(!(t>1e-22))return null;F[i][j]=sqrt(t)}
      else F[i][j]=t/F[j][j]
    }
    const z=b.slice()
    for(let i=0;i<n;i++){
      for(let k=0;k<i;k++)z[i]-=F[i][k]*z[k]
      z[i]/=F[i][i]
    }
    for(let i=n-1;i>=0;i--){
      for(let k=i+1;k<n;k++)z[i]-=F[k][i]*z[k]
      z[i]/=F[i][i]
    }
    return z
  }
  function newton(H,extra=[]){
    const pivots=x.map(r=>r.reduce((a,b)=>a[1]>b[1]?a:b)[0])
    let cols=[]
    for(const k of lenses){
      const next=new Set(x[k].map(([j])=>j))
      extra.forEach(h=>{if(h.k===k)next.add(h.j)})
      const id=pivots[k]
      for(const j of next)if(j!==id){
        const d=coords.map(()=>0)
        for(const a of axes)d[3*k+a]=profiles[k][j][a]-profiles[k][id][a]
        const norm=sqrt(dot(d,d))
        if(norm<1e-10)continue
        for(const a of axes)d[3*k+a]/=norm
        cols.push({k,j,d,norm,old:x[k].some(([i])=>i===j)})
      }
    }
    while(cols.length){
      const rhs=cols.map(r=>-dot(r.d,p.gradient)),R=cols.map(r=>H.map(h=>dot(h,r.d)))
      const Q=cols.map(a=>R.map(b=>dot(a.d,b)))
      let sol,ridge=1e-12
      for(let it=0;it<14;it++){sol=symmetricSolve(Q,rhs,ridge);if(sol)break;ridge*=10}
      if(!sol)return null
      let drop=-1,v=0
      for(let i=0;i<sol.length;i++)if(!cols[i].old&&sol[i]<v){v=sol[i];drop=i}
      if(drop>=0){cols.splice(drop,1);continue}
      const shifts=lenses.map(()=>[])
      cols.forEach(({k,j,norm},h)=>{
        const t=sol[h]/norm
        addAtom(shifts,k,j,t);addAtom(shifts,k,pivots[k],-t)
      })
      let alpha=4
      for(const k of lenses)for(const [i,w]of shifts[k])if(w<0){
        const f=x[k].find(([j])=>i===j)
        if(!f)return null
        alpha=min(alpha,f[1]/(-w))
      }
      if(!(alpha>1e-12))return null
      const y=x.map(r=>r.map(([i,w])=>[i,w]))
      for(const k of lenses)for(const [i,w]of shifts[k])addAtom(y,k,i,alpha*w)
      return y.map(normalize)
    }
    return null
  }
  for(let iteration=0;iteration<(settings.rounds||35);iteration++){
    const H=local(u,p),proposals=[],global=[],per=[]
    let gap=0
    for(const k of lenses){
      const grad=p.gradient.slice(3*k,3*k+3),current=u.slice(3*k,3*k+3),opt=[]
      const old=x[k].reduce((a,b)=>dot(grad,profiles[k][a[0]])>dot(grad,profiles[k][b[0]])?a:b)
      let best=Infinity,id
      for(const j of allowed[k]){
        counter.atoms++
        const z=profiles[k][j],price=dot(grad,z)
        if(price<best){best=price;id=j}
        for(const remove of [null,old]){
          if(remove&&remove[0]===j)continue
          const scale=remove?remove[1]:1
          const ref=remove?profiles[k][remove[0]]:current
          const d=axes.map(i=>(z[i]-ref[i])*scale)
          const slope=dot(grad,d)
          if(slope>=-1e-12)continue
          let bend=0
          for(let a=0;a<3;a++)for(let b=0;b<3;b++)bend+=d[a]*H[3*k+a][3*k+b]*d[b]
          const t=bend>0?min(1,-slope/bend):1
          opt.push({k,j,remove,amount:t*(slope+.5*t*bend),slope,t})
        }
      }
      global[k]=[[id,1]]
      gap+=dot(current,grad)-best
      opt.sort((a,b)=>a.amount-b.amount)
      if(opt.length){proposals.push(...opt.slice(0,settings.per||3));per.push(opt[0])}
    }
    proposals.sort((a,b)=>a.amount-b.amount)
    let winner=null
    function trial(q,mode){
      if(!q)return
      counter.steps++
      try{
        const v=represented(q),path=line(u,v)
        if(!path.complete||path.minimum>=p.price-(settings.tol||1e-12)||winner&&path.minimum>=winner.price)return
        const t=path.alpha,y=x.map(r=>r.map(([i,w])=>[i,w*(1-t)]))
        q.forEach((r,k)=>r.forEach(([j,w])=>addAtom(y,k,j,w*t)))
        const blend=y.map(normalize),a=represented(blend),real=result(a,true)
        if(real.price>=p.price-1e-13||winner&&real.price>=winner.price)return
        winner={mode,alpha:t,price:real.price,blend,a,real}
      }catch(e){failed.push({iteration,mode,reason:String(e)})}
    }
    trial(global,"support")
    for(const h of proposals.slice(0,settings.trials||5)){
      const y=x.slice()
      if(h.remove){
        y[h.k]=x[h.k].filter(([j])=>j!==h.remove[0]).map(t=>t.slice())
        addAtom(y,h.k,h.j,h.remove[1])
      }else y[h.k]=[[h.j,1]]
      trial(y,h.remove?"pair":"vertex")
    }
    trial(newton(H),"correct")
    trial(newton(H,per),"correct+one")
    trial(newton(H,proposals),"correct+many")
    history.push({iteration,gap,price:p.price,active:p.active,
      next:winner?.mode,alpha:winner?.alpha,after:winner?.price,atoms:x.map(r=>r.length)})
    if(!winner)break
    x=winner.blend;u=winner.a;p=winner.real
  }
  return {settings,initial,blend:x,coordinates:u,terminal:p,history,failed,counter,domains:allowed.map(r=>r.length)}
}
