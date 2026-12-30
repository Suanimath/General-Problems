// Rank real spectra by a lifted Taylor series of the common-detector error.
// Residual jets have 18 linear and 171 quadratic columns. Their norm squared
// is quartic, so mixed material directions are retained through every lens.
function series(input,model,op={}){
  const {abs,sqrt,min,max,hypot}=Math
  const G=Object.values({...input.glass,...input.catalog.new}),names=Object.keys({...input.glass,...input.catalog.new})
  const {base,units,tags,mat,Q,L}=model
  const ids=input.source.trials[0].anchor.q.ids
  const real=new Set(),cat=[]
  G.forEach((g,j)=>{const s=g.join("/");if(!real.has(s)&&!input.excluded[names[j]]){real.add(s);cat.push(j)}})
  if(cat.length!==1501||tags.length!==189)throw Error("model dimensions")
  const range=n=>Array.from({length:n},(_,i)=>i),lenses=range(6)
  const key=range(18).map(()=>range(18).map(()=>-1))
  tags.forEach(([i,j],k)=>{if(j!==undefined)key[i][j]=key[j][i]=k})
  const profiles=lenses.map(k=>G.map(g=>{
    const [f,d,c]=g.map((v,i)=>v-mat[k][i])
    const blue=f-c,partial=.3*f+.7*c-d
    return [d/units[0],blue/units[1],partial/units[2]]
  }))
  const residual2=new Float64Array(189)
  const matrix=Q.map((v,i)=>Float64Array.from(tags.map((_,j)=>i>=j?v[j]:Q[j][i])))
  const terms=new Int32Array(189)
  const begin=ids.map((id,i)=>mat[i].every((v,j)=>v===G[id][j])?id:-1)
  const work={spectra:0,comparisons:0,nominal:0,refined:0}
  function assess(choice,full=false){
    let m=0,domain=0
    for(let k=0;k<6;k++)if(choice[k]!==-1&&choice[k]!==begin[k]){
      const p=profiles[k][choice[k]]
      for(let i=0;i<3;i++){
        const j=3*k+i
        terms[m++]=j;residual2[j]=p[i]
        domain=max(domain,abs(p[i])/(op.motion?.[i]??[40,50,35][i]))
      }
    }
    const r=m
    for(let i=0;i<r;i++)for(let j=i;j<r;j++){
      const u=terms[i],v=terms[j],k=key[u][v]
      terms[m++]=k;residual2[k]=residual2[u]*residual2[v]
    }
    let first=0,second=0,third=0,fourth=0,gauss=0
    for(let i=0;i<m;i++){
      const k=terms[i],x=residual2[k],row=matrix[k]
      let dot=.5*row[k]*x
      if(i<r){
        for(let j=0;j<i;j++){const p=terms[j];dot+=row[p]*residual2[p]}
        first+=L[k]*x;gauss+=x*dot
      }else{
        for(let j=r;j<i;j++){const p=terms[j];dot+=row[p]*residual2[p]}
        second+=L[k]*x;fourth+=x*dot
        let q=0
        for(let j=0;j<r;j++){const p=terms[j];q+=row[p]*residual2[p]}
        third+=x*q
      }
    }
    work.comparisons+=m*(m+1)/2
    work.nominal++
    const q0=base+first+gauss,q2=q0+second,q4=q2+third+fourth
    const v={choice:choice.slice(),q0,q2,q4,first,second,third,fourth,gauss,domain}
    if(!full)return v
    work.refined++
    const X=range(23).map(()=>0),margins=model.margin.slice()
    for(let i=0;i<m;i++){
      const k=terms[i],x=residual2[k],z=model.shape[k],s=model.slack[k]
      for(let j=0;j<23;j++)X[j]+=x*z[j]
      for(let j=0;j<s.length;j++)margins[j]+=x*s[j]
    }
    const margin=min(...margins)
    const maxPower=max(...X.slice(0,11).map(abs)),maxLength=max(...X.slice(11,22).map(abs))
    const cost=q4+(op.penalty??.015)*margins.reduce((s,q)=>s+min(q,0)**2,0)
    const energy=x=>base+x*(first+x*(gauss+second+x*(third+x*fourth)))
    const derivative=x=>first+x*(2*(gauss+second)+x*(3*third+4*fourth*x))
    const critical=[0,1]
    if(fourth>0){
      const a=12*fourth,b=6*third,c=2*(gauss+second),disc=b*b-4*a*c
      if(disc>=0)for(const w of [-1,1]){
        const z=(-b+w*sqrt(disc))/(2*a)
        if(z>0&&z<1)critical.push(z)
      }
    }
    critical.sort((x,y)=>x-y)
    let minE=min(base,q4),alpha=q4<base?1:0
    for(let i=1;i<critical.length;i++){
      let x=critical[i-1],y=critical[i]
      if(!(derivative(x)<0&&derivative(y)>0))continue
      for(let j=0;j<45;j++){const z=.5*(x+y);if(derivative(z)<0)x=z;else y=z}
      const t=.5*(x+y),e=energy(t)
      if(e<minE){minE=e;alpha=t}
    }
    const changed=lenses.filter(i=>choice[i]!==begin[i]&&choice[i]!==-1)
    const labels=changed.map(i=>[i,choice[i],names[choice[i]]])
    return {...v,labels,margin,contact:margins.indexOf(margin),maxPower,maxLength,
      alpha,minE,cost,...(op.geometry?{X,margins}:{})}
  }
  const targets=op.targets?.map(q=>{
    const x=begin.slice()
    q.forEach(([k,h])=>x[k]=h)
    return assess(x,true)
  })
  if(op.only)return {targets,work}
  const nKeep=op.keep||12,nPer=op.pool||22,size=op.beam||36
  const rank=(arr,f,n)=>arr.slice().sort((a,b)=>a[f]-b[f]).slice(0,n)
  const summary=(items,f,n=nKeep)=>rank(items,f,n).map(x=>assess(x.choice,true))
  const sets=[],per=[],available=[]
  for(const k of lenses){
    const list=[]
    for(const j of cat)if(j!==begin[k]){
      const x=begin.slice();x[k]=j
      const z=assess(x)
      work.spectra++
      if(z.domain<=(op.radius??1))list.push(z)
    }
    const keep=new Set()
    for(const h of ["q0","q4","q2"])for(const v of rank(list,h,nPer))keep.add(v.choice[k])
    const valid=Array.from(keep)
    sets.push(valid)
    const full=list.map(t=>assess(t.choice,true))
    per.push({k,distinct:list.length,retained:valid.length,
       gauss:summary(list,"q0",2),quartic:summary(list,"q4",2),endpoint:summary(full,"cost",2),
       arc:summary(full,"minE",2)})
    for(const x of full)available.push(x)
  }
  const layers=[]
  function layer(bucket,h){
    const valid=bucket.filter(t=>t.choice.every(v=>v!==-1))
    const stay=new Map()
    const add=(a,field,n)=>{for(const v of rank(a,field,n))stay.set(v.choice.join("/"),v)}
    const seen=new Map()
    for(const f of ["q4","q0"])for(const v of rank(bucket,f,size*2))seen.set(v.choice.join("/"),v)
    for(const f of ["q4","q0"])for(const v of rank(valid,f,size))seen.set(v.choice.join("/"),v)
    const full=Array.from(seen.values()).map(v=>assess(v.choice,true))
    const feasible=full.filter(t=>t.choice.every(v=>v!==-1))
    add(full,"cost",size);add(full,"q4",size);add(full,"q0",size>>1)
    add(feasible,"cost",size>>1)
    layers.push({changed:h,distinct:bucket.length,real:valid.length,
      gauss:summary(valid,"q0"),quartic:summary(valid,"q4"),cost:summary(feasible,"cost"),
      low:valid.filter(t=>t.q4<base).length})
    return Array.from(stay.values())
  }
  let previous=layer(available,1)
  for(let h=2;h<=(op.depth??4);h++){
    let bucket=[]
    if(h===2){
      for(let i=0;i<6;i++)for(let j=i+1;j<6;j++)
        for(const a of sets[i])for(const b of sets[j]){
          const x=begin.slice()
          x[i]=a;x[j]=b
          bucket.push(assess(x))
        }
    }else{
      const used=new Set()
      for(const row of previous)for(let j=0;j<6;j++)if(row.choice[j]===begin[j])
        for(const b of sets[j]){
          const x=row.choice.slice();x[j]=b
          const name=x.join("/");if(used.has(name))continue
          used.add(name);bucket.push(assess(x))
        }
    }
    if(!bucket.length)break
    previous=layer(bucket,h)
  }
  return {base,begin,targets,per,layers,sets,work}
}
