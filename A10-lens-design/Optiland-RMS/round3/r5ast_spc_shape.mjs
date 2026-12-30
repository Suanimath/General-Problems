// Full, common-detector Lagrangian Hessian on the real six-lens surface chart.
// Directional units are the same as in normalLift() for the 18 spectral axes.
function shape(model,{sample,solve,rows,dot,arm}){
  const range=n=>Array.from({length:n},(_,i)=>i)
  const {abs,max,sqrt}=Math
  const X=range(41),Z=range(23),U=range(18),C=range(37)
  const unit=arm.units||[.002,.0001,.00001],anchor=model.active
  const B=X.map(i=>X.map(j=>+(i===j)))
  for(const i of U){
    const j=i%3,x=23+3*Math.floor(i/3),t=B[23+i],u=unit[j]
    const p=[[1,1,1],[.7,0,-.3],[1,0,1]][j]
    p.forEach((a,k)=>t[x+k]=a*u)
  }
  const init=sample(X.map(()=>0),true),res=init.residual
  const jet=arm.jet(B,init),first=jet.first
  const grad0=first.map(p=>dot(p.image,res)),A=C.map(i=>first.map(t=>t.slack[i]))
  const H=first.map(r=>first.map(t=>dot(r.image,t.image)))
  const R=X.map(()=>X.map(()=>0)),D=C.map(()=>X.map(()=>X.map(()=>0)))
  for(const {pair:[i,j],image,slack}of jet.second){
    const f=i===j?2:1
    R[i][j]=R[j][i]=f*dot(res,image)
    for(const k of C)D[k][i][j]=D[k][j][i]=f*slack[k]
  }
  const mu=model.mu
  const gradient=grad0.map((v,i)=>v-dot(mu,anchor.map(h=>A[h][i])))
  const T=X.map(i=>X.map(j=>H[i][j]+R[i][j]-dot(mu,anchor.map(h=>D[h][i][j]))))
  function reduced(M){
    const K=Z.map(i=>[...Z.map(j=>M[i][j]),...anchor.map(h=>-A[h][i])])
    for(const h of anchor)K.push([...Z.map(j=>-A[h][j]),...anchor.map(()=>0)])
    const columns=U.map(i=>solve(K,[...Z.map(j=>-M[j][23+i]),...anchor.map(k=>A[k][23+i])]))
    const S=columns.map(p=>p.slice(0,23)),lambda=columns.map(p=>p.slice(23))
    const Q=U.map(i=>U.map(j=>M[23+i][23+j]+dot(S[j],M[23+i].slice(0,23))-dot(lambda[j],anchor.map(h=>A[h][23+i]))))
    const full=U.map(i=>[...S[i],...U.map(j=>+(i===j))])
    const price=full.map((v,i)=>dot(v,grad0))
    const Mv=full.map(v=>M.map(row=>dot(row,v)))
    const skew=max(...U.map(i=>max(...U.map(j=>abs(Q[i][j]-Q[j][i])))))
    const tangent=max(...U.map(i=>max(...anchor.map(h=>abs(dot(A[h],full[i]))))))
    const kkt=max(...U.map(i=>max(...Z.map(j=>abs(Mv[i][j]-dot(lambda[i],anchor.map(h=>A[h][j])))))))
    const symmetric=max(...U.map(i=>max(...U.map(j=>abs(Q[i][j]-dot(Mv[i],full[j]))))))
    const prices=max(...U.map(i=>abs(price[i]-gradient[i+23])))
    return {Q,S,lambda,price,skew,tangent,kkt,symmetric,prices}
  }
  const actual=reduced(T),gauss=reduced(H)
  const errors=first.map((p,i)=>{
    const f=rows.map(r=>dot(r.slice(1),B[i]))
    const slack=model.A.map(row=>dot(row,B[i]))
    const dr=f.map((q,j)=>p.image[j]-q)
    return {residual:sqrt(dot(dr,dr)),maxSlack:max(...slack.map((v,j)=>abs(v-p.slack[j])))}
  })
  const stationarity=max(...gradient.slice(0,23).map(abs))
  const guard={...jet.check,stationarity,errors,init:dot(res,res)/2}
  const answer={guard,anchor,mu,unit,mat:model.mat,grad0,gradient,A,H,R,T,actual,gauss,margin:init.margin}
  if(arm.keepD)answer.curvature=D
  return answer
}
