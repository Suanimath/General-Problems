// Audit Fig. 20 and S3 from arXiv:2612.13732v1. Source assets not redistributed.
const origin='https://arxiv.org/src/2612.13732v1';
const sha='159cdb93371161ef9e44c50b58f77990198c06d623aa252263a0aea969d36aae';
const cards=[
 [4.84,2.09,[1.05,3.90,23.12],'862521a66be4ac25dfa9b36778632a1bd9d51520b962abf563875653e908a7c8'],
 [4.85,3.70,[2.46,5.56,41.43],'a53091f705d68800fe9d20a7e2165c948bff81aaf4988913a29fd416663b85ad'],
 [4.97,4.27,[1.81,5.30,55.61],'4dd2ad5077bc68c17cdd7c1c36f3a3b4cd1d9c9c227c4f04e11b6b8c5fcd793b'],
 [4.17,5.96,[1.72,5.64,28.70],'dd47f8ae84ed659437c66d8e5a4b17f4df4d5bed83bde2af0d70f09d0495edc2']];
function inspect([fnum,label,field,sha],k){
 const [a,b,c]=field, eq6=(a+b+c)/3, edge=(a+2*b+4*c)/7;
 if(!(eq6-label>.01&&edge-label>.01))throw Error();
 return {file:'content/topology_cards/sixlet_'+(k+1)+'.png',sha,fnum,label,field,eq6,edge};
}
const fixed_ratio=Math.max(...cards[3][2].map((v,i)=>(v+.005)/(cards[0][2][i]-.005)));
const label_ratio_min=(5.96-.005)/(2.09+.005);
if(!(label_ratio_min>fixed_ratio))throw Error('common weights not ruled out');
const n_after=[1.5,1,1.6,1,1.7,1,1.8,1,1.6,1,1.5,1];
const literal_s3=n_after.map(n=>.02/12/(n-1));
const rows={origin,sha,units:'um',diagnostic:'arithmetic means of the field captions only',
 cards:cards.map(inspect),fixed_ratio,label_ratio_min,
 failed_literal_exits:literal_s3.filter(x=>!Number.isFinite(x)).length};
console.log(JSON.stringify(rows));
