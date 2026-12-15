const assert=require('node:assert/strict')
const vm=require('node:vm')
vm.runInThisContext(require('node:fs').readFileSync(__dirname+'/model.js','utf8'))
const rows=sample().slice(1)
assert.equal(csv('a,b\n"foo,bar",2')[1][0],'foo,bar')
for(const reg of [false,true]){
 const model=train(rows,reg?3:5,[0,1,2,4],reg)
 const pred=model.predict([12,76,4,1])
 assert.ok(Math.abs(pred.base+pred.phi.reduce((a,b)=>a+b)-pred.score)<1e-8)
 assert.equal(model.n+model.t,640)
 console.log(model.scores,pred.value)
}
