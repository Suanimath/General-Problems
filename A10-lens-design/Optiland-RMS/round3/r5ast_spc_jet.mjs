// Dense second-order real ray transport. Coefficients of mixed monomials
// are ordinary Taylor coefficients, with a half only on diagonal second terms.
function rayJets(directions,init){
  const {rays,maxima,ct,dt,Nt,shift,face,efl,fno,rim}=init.direct
  const {abs,sqrt,max,min}=Math
  const n=directions.length,L=1+n+n*(n+1)/2
  const pool=[]
  let head=0,ops=0,steps=0
  function take(){ops++;return pool[head++]??(pool[head-1]=new Float64Array(L))}
  function scalar(a,col=-1,rate=1){
    const y=take();y.fill(0);y[0]=a
    if(col>=0)for(let i=0;i<n;i++)y[1+i]=directions[i][col]*rate
    return y
  }
  function lin(x,a,b=0){
    const y=take()
    for(let i=0;i<L;i++)y[i]=a*x[i]
    y[0]+=b
    return y
  }
  function add(x,z){
    const y=take()
    for(let i=0;i<L;i++)y[i]=x[i]+z[i]
    return y
  }
  function sub(x,z){
    const y=take()
    for(let i=0;i<L;i++)y[i]=x[i]-z[i]
    return y
  }
  function mul(x,z){
    const y=take(),a=x[0],b=z[0]
    y[0]=a*b
    for(let i=1;i<L;i++)y[i]=b*x[i]+a*z[i]
    let k=1+n
    for(let i=1;i<=n;i++){
      y[k++]+=x[i]*z[i]
      for(let j=i+1;j<=n;j++)y[k++]+=x[i]*z[j]+x[j]*z[i]
    }
    return y
  }
  function unary(x,a,b,c){
    const y=take()
    y[0]=a
    for(let i=1;i<L;i++)y[i]=b*x[i]
    let k=1+n
    for(let i=1;i<=n;i++){
      const t=c*x[i]
      y[k++]+=t*x[i]
      for(let j=i+1;j<=n;j++)y[k++]+=2*t*x[j]
    }
    return y
  }
  function root(x){
    const a=sqrt(x[0])
    if(!(a>0))throw Error("square root")
    return unary(x,a,.5/a,-.125/(x[0]*a))
  }
  function inv(x){
    const a=1/x[0]
    return unary(x,a,-a*a,a*a*a)
  }
  const one=scalar(1)
  const sq=x=>mul(x,x)
  const sqsum=(x,y)=>add(sq(x),sq(y))
  const div=(x,y)=>mul(x,inv(y))
  const c=ct.map((v,j)=>scalar(v,j===8?-1:j-(j>8),.01))
  const d=dt.map((v,j)=>scalar(v,j===11?-1:11+j))
  const N=Nt.map((g,i)=>g.map((v,h)=>i%2?scalar(v,23+3*(i>>1)+h):one))
  let A=one,C=scalar(0),R
  for(let k=0;k<12;k++){
    if(k===face)R=lin(A,efl/(2*fno))
    C=sub(C,mul(mul(sub(N[k+1][1],N[k][1]),c[k]),A))
    if(k<11)A=add(A,div(mul(C,d[k]),N[k+1][1]))
  }
  d[11]=sub(scalar(shift,22,.05),div(A,C))
  const scale=lin(C,-efl),shrink=inv(scale)
  for(let k=0;k<12;k++){c[k]=mul(c[k],shrink);d[k]=mul(d[k],scale)}
  const ratios=Array.from({length:3},(_,w)=>c.map((v,i)=>div(N[i][w],N[i+1][w])))
  const mark=head
  const maxRad=[],images=[],means=new Map()
  let errX=0,errAim=0,errQuadratic=0
  for(const r of rays){
    head=mark
    const t=ratios[r.wave],[a,b,u0,v0,w0]=r.steps[0].before
    const sourceX=scalar(a),sourceY=scalar(b),fixed=head
    for(let pass=0;pass<3;pass++){
      head=fixed
      let X=sourceX,Y=sourceY,u=scalar(u0),v=scalar(v0),w=scalar(w0)
      for(let i=0;i<12;i++){
        steps++
        const h=sqsum(X,Y)
        const B=sub(w,mul(c[i],add(mul(X,u),mul(Y,v))))
        const D=sub(sq(B),mul(sq(c[i]),h)),alpha=root(D)
        const zeta=div(mul(c[i],h),add(B,alpha))
        const x=add(X,mul(u,zeta)),y=add(Y,mul(v,zeta))
        if(i===face){
          if(pass<2){
            const J=r.J
            for(let k=1;k<L;k++){
              const dx=r.a*R[k]-x[k],dy=r.b*R[k]-y[k]
              sourceX[k]+=(J[3]*dx-J[1]*dy)/r.det
              sourceY[k]+=(J[0]*dy-J[2]*dx)/r.det
            }
            break
          }
          for(let k=1;k<L;k++){
            const err=max(abs(x[k]-r.a*R[k]),abs(y[k]-r.b*R[k]))
            if(k<=n)errAim=max(errAim,err);else errQuadratic=max(errQuadratic,err)
          }
        }
        if(pass===2 && r.steps[i]===maxima[i].point)
          maxRad[i>>1]=lin(root(sqsum(x,y)),1,rim).slice()
        const z=mul(w,zeta),beta=root(sub(one,mul(sq(t[i]),sub(one,D))))
        const q=sub(beta,mul(t[i],alpha)),p=mul(c[i],q)
        u=sub(mul(t[i],u),mul(x,p))
        v=sub(mul(t[i],v),mul(y,p))
        w=add(mul(t[i],w),sub(q,mul(z,p)))
        const step=div(sub(d[i],z),w)
        X=add(x,mul(u,step))
        Y=add(y,mul(v,step))
      }
      if(pass===2&&r.weight){
        const mean=means.get(r.theta)??new Float64Array(L)
        for(let i=0;i<L;i++)mean[i]+=Y[i]*r.weight/3
        means.set(r.theta,mean)
        errX=max(errX,abs(X[0]-r.X),abs(Y[0]-r.Y))
        images.push({x:X.slice(),y:Y.slice(),mean,factor:sqrt(1e6*r.weight/15)})
      }
    }
  }
  const first=directions.map(()=>({image:new Float64Array(2*images.length),slack:[]}))
  const second=[]
  for(let i=0;i<n;i++)for(let j=i;j<n;j++)
    second.push({pair:[i,j],image:new Float64Array(2*images.length),slack:[]})
  const terms=[...first,...second]
  let row=0
  for(const {x,y,mean,factor}of images){
    for(let i=0;i<terms.length;i++){
      terms[i].image[row]=x[i+1]*factor
      terms[i].image[row+1]=(y[i+1]-mean[i+1])*factor
    }
    row+=2
  }
  head=mark
  const sag=(v,h)=>div(mul(v,sq(h)),add(one,root(sub(one,sq(mul(v,h))))))
  const contact=[]
  let ttl=scalar(80-2e-9)
  for(let k=0;k<12;k++){
    const last=k===11,U=maxRad[k>>1],V=last?U:maxRad[(k+1)>>1]
    const w=U[0]<=V[0]?U:V
    contact.push(lin(d[k],1,-(last?10:k%2?0:2)-1e-9))
    contact.push(last?one:lin(add(sub(d[k],sag(c[k],w)),sag(c[k+1],w)),1,-(k%2?0:1)-1e-9))
    contact.push(lin(mul(c[k],U),-Math.sign(c[k][0]),.992))
    ttl=sub(ttl,d[k])
  }
  contact.push(ttl)
  const zeroSlack=max(...contact.map((v,i)=>abs(v[0]-init.margin[i])))
  for(const s of contact)terms.forEach((t,i)=>t.slack.push(s[1+i]))
  if(![errX,errAim,errQuadratic,zeroSlack].every(Number.isFinite))throw Error("invalid derivative")
  return {first,second,check:{n,steps,ops,maxJets:pool.length,errX,errAim,errQuadratic,zeroSlack}}
}
