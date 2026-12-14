/* Joined with the local JS modules by verify.py. No code from the
 * HTML document is executed. This program reads only input JSON from stdin.
 */
const assert=require('node:assert/strict')
const fs=require('node:fs')
const reviewInput=JSON.parse(fs.readFileSync(0,'utf8'))
async function review() {
  const data=reviewInput
  const result={readouts:{},models:{},generation:{},badInputs:0}
  if(data.stream) {
    if(data.rankProof) {
      result.proof=await RankCertificate.verify(data.stream,data.rankProof,data.testLabels)
      const bad={...data.rankProof,alternateHash:'f'.repeat(64)}
      await assert.rejects(RankCertificate.verify(data.stream,bad,data.testLabels))
    }
    const engine=ReadoutReceiver.init(data.stream)
    for(const mode of ['ABCD','BCDA','BACD','null']) {
      for(const n of [8,16,32,64,128,256,512]) {
        const head=await engine.run(mode,n)
        const k='s0_'+n+'_'+mode
        result.readouts[k]={sha256:head.sha256,outputs:head.outputs}
      }
    }
    const compiler=ReadoutReceiver.makeCompiler(data.stream.requests)
    const {q,r}=ReadoutReceiver.replay(data.stream,'ABCD',8).last
    const lower=(a,b)=>compiler.lower('POST','/v1/queue',200,'application/json',a,b)
    for(const [req,res] of [[q,r.slice(0,-1)+',"queue":"A"}'],[q,r.replace('id','key')],[q+' ',r],[q,r.slice(0,-3)+'Z"}'],[q,'{}'],[q,q.repeat(30)]]) {
      assert.throws(()=>lower(req,res))
      result.badInputs++
    }
    assert.equal(lower(q,r).sequence,0)
    assert.throws(()=>lower(q,r))
    result.badInputs++
    await assert.rejects(ReadoutReceiver.init({...data.stream,sha256:'f'.repeat(64)}).run('ABCD',8))
    result.badInputs++
  }
  for(const [key,source] of Object.entries(data.models)) {
    const {bytes,sha256}=source
    const test=await ByteModel.fromBase64(bytes,sha256)
    const altered=bytes.slice(0,200)+(bytes[200]==='A'?'B':'A')+bytes.slice(201)
    await assert.rejects(ByteModel.fromBase64(altered,sha256))
    assert.equal(test.sha256,sha256)
    assert.throws(()=>test.scan(''))
    assert.throws(()=>test.scan('a'.repeat(95)))
    if(key.startsWith('subject-')) {
      const report=[]
      for(const text of data.test) {
        const output=test.complete(text)
        report.push(Buffer.from(output.bytes).toString('hex'))
      }
      result.generation[key.slice(8)]=report
    } else {
      const b=[],letters=[]
      for(const text of data.test) {
        const v=test.scan(text,true),quick=test.scan(text)
        assert.equal(v.route,quick.route)
        assert.equal(v.top[0].byte,quick.top[0].byte)
        b.push(...v.next)
        letters.push(v.route)
      }
      result.models[key]={bytes:b,letters,sha256,faultRejected:true}
    }
    process.stderr.write('Checked '+key+'\n')
  }
  process.stdout.write(JSON.stringify(result))
}
review().catch(e=>{console.error(e);process.exitCode=1})
