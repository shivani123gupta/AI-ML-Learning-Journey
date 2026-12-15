const avg=a=>a.reduce((s,v)=>s+v,0)/a.length
const unique=a=>[...new Set(a)]
const numeric=v=>v!==''&&Number.isFinite(+v)
function rng(seed){return ()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)}
function sample(){
 const rand=rng(71),n=m=>Math.floor(rand()*m)
 return [['Tenure','Monthly spend','Support calls','Usage hours','Late payments','Churn'],...Array.from({length:640},()=>{
 let a=1+n(60),b=20+n(100),c=n(6),d=5+n(80),e=n(4)
 return [a,b,c,d,e,c*12+e*14+b*.32-a*.65-d*.55+rand()*45>84?'Yes':'No'].map(String)
 })]
}
function csv(s){
 let rows=[],r=[],v='',q=false
 s=s.replace(/^\uFEFF/,'').replace(/\r\n?/g,'\n')+'\n'
 for(let i=0;i<s.length;i++){
 const c=s[i]
 if(c==='"'){if(q&&s[i+1]==='"'){v+=c;i++}else q=!q}
 else if(!q&&(c===','||c==='\n')){r.push(v.trim());v='';if(c==='\n'){if(r.some(Boolean))rows.push(r);r=[]}}
 else v+=c
 }
 if(q)throw Error('Unclosed quote in CSV')
 return rows
}
function train(rows,target,features,reg){
 const rand=rng(91),data=unique(rows.map(r=>JSON.stringify(r))).map(s=>JSON.parse(s)).filter(r=>r[target]!=='')
 if(data.length<20||!features.length)throw Error('Choose a target and at least one numeric input. Training needs 20 unique labeled rows.')
 if(reg&&!data.every(r=>numeric(r[target])))throw Error('Regression requires a numeric target.')
 if(!reg&&(unique(data.map(r=>r[target])).length>15||unique(data.map(r=>r[target])).length<2))throw Error('Choose a target with 2–15 classes or switch to regression.')
 for(let i=data.length-1;i;i--){let j=Math.floor(rand()*(i+1));[data[i],data[j]]=[data[j],data[i]]}
 const test=data.splice(0,Math.ceil(data.length*.2))
 const means=features.map(j=>avg(data.filter(r=>numeric(r[j])).map(r=>+r[j])))
 if(!means.every(Number.isFinite))throw Error('An input has no training values.')
 const scales=features.map((j,i)=>Math.sqrt(avg(data.filter(r=>numeric(r[j])).map(r=>(+r[j]-means[i])**2)))||1)
 const norm=x=>x.map((v,i)=>numeric(v)?(+v-means[i])/scales[i]:0)
 const inputs=r=>features.map(j=>r[j]),X=data.map(r=>norm(inputs(r))),Y=data.map(r=>reg?+r[target]:r[target])
 function neighbors(x){
 const z=norm(x)
 return X.map((r,i)=>[r.reduce((s,v,j)=>s+(v-z[j])**2,0),Y[i]]).sort((a,b)=>a[0]-b[0]).slice(0,11).map(p=>p[1])
 }
 function vote(a){if(reg)return avg(a)
 const counts=new Map()
 a.forEach(v=>counts.set(v,(counts.get(v)||0)+1))
 return [...counts].sort((a,b)=>b[1]-a[1])[0][0]}
 const baseline=vote(Y),ks=[3,7,11],scores=[0,0,0,0]
 for(const r of test){
 let ns=neighbors(inputs(r))
 ;[...ks.map(k=>vote(ns.slice(0,k))),baseline].forEach((v,i)=>scores[i]+=(reg?Math.abs(v-r[target]):Number(v===r[target]))/test.length)
 }
 const best=ks.reduce((a,k,i)=>(reg?scores[i]<scores[a]:scores[i]>scores[a])?i:a,0),k=ks[best]
 function predict(x){
 const ns=neighbors(x).slice(0,k),value=vote(ns),N=1<<x.length
 const results=Array.from({length:N},(_,m)=>{
 const a=neighbors(x.map((v,i)=>m>>i&1?v:means[i])).slice(0,k)
 return reg?avg(a):a.filter(y=>y===value).length/k
 })
 const fact=n=>n?n*fact(n-1):1
 const phi=x.map((_,i)=>results.reduce((s,v,m)=>{
 if(m>>i&1)return s
 const n=m.toString(2).split('1').length-1
 return s+(results[m|1<<i]-v)*fact(n)*fact(x.length-n-1)/fact(x.length)
 },0))
 return {value,phi,base:results[0],score:results[N-1]}
 }
 return {scores,k,means,predict,n:data.length,t:test.length,reg,features}
}
