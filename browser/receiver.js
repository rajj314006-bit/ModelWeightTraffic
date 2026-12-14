/*
 * Deterministic in-memory replay of registered application frames.
 * See src/traffic.py for the HTTPS endpoint and src/compiled.py for the
 * compiled rank-one updater. This independent reader uses a growing dual
 * Cholesky factor. It consumes neither teacher output rows nor test labels.
 */
const ReadoutReceiver = (() => {
  'use strict'
  const WIDTH=2048, TRAIN=512, PROBES=192, K=4, ALPHABET='ABCD'
  const allowedSizes=new Set([8,16,32,64,128,256,512])
  const encoder=new TextEncoder()
  const prefix=encoder.encode('head-v1\u0000score.weight\u0000little-f32\u00004x2048\u0000ABCD\u0000')
  async function sha(bytes) {
    if(!globalThis.crypto?.subtle) throw new Error('Secure SHA-256 is unavailable in this browser.')
    const s=await crypto.subtle.digest('SHA-256',bytes)
    return Array.from(new Uint8Array(s),v=>v.toString(16).padStart(2,'0')).join('')
  }
  async function fingerprint(w) {
    if(w.length!==K*WIDTH) throw new Error('Readout shape differs.')
    const packed=new Uint8Array(prefix.length+4*w.length)
    packed.set(prefix)
    const view=new DataView(packed.buffer,prefix.length)
    for(let i=0;i<w.length;i++) {
      if(!Number.isFinite(w[i]))throw new Error('Invalid tensor value.')
      view.setFloat32(i*4,w[i],true)
    }
    return sha(packed)
  }
  function makeCompiler(requests) {
    const expected=new Map(requests.map(q=>[JSON.parse(q).id,q]))
    if(expected.size!==requests.length)throw new Error('Duplicate setup ID.')
    const seen=new Set()
    function lower(method,path,status,type,q,r) {
      if(method!=='POST'||path!=='/v1/queue'||status!==200||type!=='application/json')throw new Error('HTTP envelope')
      if(typeof q!=='string'||typeof r!=='string'||encoder.encode(q).length>1024||encoder.encode(r).length>1024)throw new Error('Frame size')
      const req=JSON.parse(q),reply=JSON.parse(r)
      // Strict equality with the canonical fixtures also rejects extra fields,
      // duplicate keys, and unrecognized JSON spellings in this browser lab.
      if(typeof req.id!=='string'||expected.get(req.id)!==q||seen.has(req.id))throw new Error('Unregistered or repeated request')
      const answer=reply.queue
      if(typeof answer!=='string'||answer.length!==1||!ALPHABET.includes(answer))throw new Error('Answer letter')
      if(reply.id!==req.id||r!==JSON.stringify({id:req.id,queue:answer}))throw new Error('Unmatched response')
      const ev={sequence:seen.size,feature_key:req.id,answer:ALPHABET.indexOf(answer)}
      seen.add(req.id)
      return ev
    }
    return {lower}
  }
  function replay(stream,mode,n) {
    if(!allowedSizes.has(n)||!['ABCD','BCDA','BACD','null'].includes(mode))throw new Error('Replay setting')
    if(stream.requests.length!==TRAIN||stream.answers.length!==TRAIN)throw new Error('Training count')
    const compiler=makeCompiler(stream.requests.slice(0,n))
    const labels=new Uint8Array(n)
    let last
    for(let i=0;i<n;i++) {
      const q=stream.requests[i]
      const req=JSON.parse(q)
      const queue=mode==='null'?stream.shuffled[n][i]:mode[ALPHABET.indexOf(stream.answers[i])]
      const r=JSON.stringify({id:req.id,queue})
      const event=compiler.lower('POST','/v1/queue',200,'application/json',q,r)
      labels[event.sequence]=event.answer
      if(i===n-1)last={q,r,event,ticket:req.ticket,queue}
    }
    return {labels,last}
  }
  async function features(source) {
    if(source.bf16.length>4000000)throw new Error('Feature size')
    const text=atob(source.bf16)
    if(text.length!==(TRAIN+PROBES)*WIDTH*2)throw new Error('Feature layout')
    const data=new Uint8Array(text.length)
    for(let j=0;j<data.length;j++)data[j]=text.charCodeAt(j)
    if(await sha(data)!==source.sha256)throw new Error('Feature digest mismatch')
    const cell=new DataView(new ArrayBuffer(4)), vectors=[]
    let pos=0
    for(let j=0;j<TRAIN+PROBES;j++) {
      const x=new Float64Array(WIDTH)
      let norm=0, compensation=0
      for(let a=0;a<WIDTH;a++) {
        cell.setUint16(2,data[pos]+256*data[pos+1],true)
        pos+=2
        const v=cell.getFloat32(0,true)
        x[a]=v
        const y=v*v-compensation, t=norm+y
        compensation=(t-norm)-y
        norm=t
      }
      if(!Number.isFinite(norm)||norm===0)throw new Error('Unknown feature norm')
      norm=Math.sqrt(norm)
      for(let a=0;a<WIDTH;a++)x[a]/=norm
      vectors.push(x)
    }
    return vectors
  }
  // Only the triangular factor is shared across replays. Every response
  // and every learned score is computed anew for the selected policy.
  function append(L,x) {
    const i=L.length, row=new Float64Array(i+1), a=x[i]
    for(let j=0;j<=i;j++) {
      const b=x[j]
      // Compensated sums reduce rounding differences in the Gram matrix.
      let val=0, compensation=0
      for(let u=0;u<WIDTH;u++) {
        const y=a[u]*b[u]-compensation, t=val+y
        compensation=(t-val)-y
        val=t
      }
      if(j===i)val+=0.1
      const prev=j===i?row:L[j]
      for(let u=0;u<j;u++)val-=row[u]*prev[u]
      row[j]=j===i?Math.sqrt(val):val/prev[j]
    }
    if(!(row[i]>0))throw new Error('Positive definiteness check failed')
    L.push(row)
  }
  function solve(L,x,labels) {
    const n=labels.length, w=new Float32Array(K*WIDTH)
    for(let k=0;k<K;k++) {
      const out=new Float64Array(n)
      for(let i=0;i<n;i++) {
        let v=(labels[i]===k?1:0)-.25
        for(let j=0;j<i;j++)v-=L[i][j]*out[j]
        out[i]=v/L[i][i]
      }
      const row=new Float64Array(WIDTH)
      for(let i=n-1;i>=0;i--) {
        let v=out[i]
        for(let j=n-1;j>i;j--)v-=L[j][i]*out[j]
        v/=L[i][i]
        out[i]=v
        const f=x[i]
        for(let a=0;a<WIDTH;a++)row[a]+=v*f[a]
      }
      w.set(row,k*WIDTH)
    }
    return w
  }
  function predict(x,w) {
    const outputs=[]
    for(let i=TRAIN;i<x.length;i++) {
      const vec=x[i]
      let high=-Infinity, choice=0
      for(let k=0;k<K;k++) {
        let score=0, off=k*WIDTH
        for(let j=0;j<WIDTH;j++)score+=w[off+j]*vec[j]
        if(score>high) {high=score;choice=k}
      }
      outputs.push(choice)
    }
    return outputs
  }
  function init(source) {
    const L=[]
    let saved
    async function run(mode,n,yieldToUI=async()=>{}) {
      const {labels,last}=replay(source,mode,n)
      if(!saved)saved=features(source)
      const x=await saved
      while(L.length<n) {
        for(let end=Math.min(n,L.length+24);L.length<end;) append(L,x)
        if(L.length<n)await yieldToUI()
      }
      const weights=solve(L,x,labels)
      const sha256=await fingerprint(weights)
      const outputs=predict(x,weights)
      return {weights,sha256,outputs,last}
    }
    return {run}
  }
  return {init,makeCompiler,replay,fingerprint}
})()

/* Compare measured tokens in the browser, only after a local head matches
 * their lookup key. The bank uses the disjoint 128-example reference only.
 * The paired elimination option needs extra baseline answers on the same
 * registered requests. It is intentionally independent of cosine ranking.
 */
const CatalogSearch = (() => {
  'use strict'
  function values(text,n) {
    const src=atob(text)
    if(src.length!==4*n)throw new Error('Unexpected stored descriptor dimension')
    const buf=new DataView(Uint8Array.from(src,x=>x.charCodeAt(0)).buffer)
    const a=new Float64Array(n)
    for(let i=0;i<n;i++) {
      a[i]=buf.getFloat32(4*i,true)
      if(!Number.isFinite(a[i]))throw new Error('Invalid descriptor')
    }
    return a
  }
  function mean(z) {
    const v=new Float64Array(128)
    for(let j=0;j<z.length;j++)v[j%128]+=z[j]/32
    return v
  }
  function cosine(a,b) {
    let s=0,f=0,g=0
    if(a.length!==b.length)throw new Error('Shape mismatch')
    for(let i=0;i<a.length;i++) {
      s+=a[i]*b[i]
      f+=a[i]*a[i]
      g+=b[i]*b[i]
    }
    if(!(f*g>0))throw new Error('Empty descriptor')
    return Math.max(-1,Math.min(1,s/Math.sqrt(f*g)))
  }
  function mapRows(source,policy) {
    const h=new Float32Array(source.length)
    for(let k=0;k<4;k++) {
      h.set(source.subarray(k*2048,(k+1)*2048),'ABCD'.indexOf(policy[k])*2048)
    }
    return h
  }
  function identify(data) {
    const w=values(data.original,8192)
    const bank=Object.entries(data.catalog).map(([code,text])=>{
      const z=values(text,4096)
      return {code,ordered:z,mean:mean(z),raw:mapRows(w,code)}
    })
    function rank(head) {
      const txt=data.queries[head.sha256]
      if(!txt)throw new Error('No stored descriptor for this weight digest.')
      const z=values(txt,4096)
      const query={ordered:z,mean:mean(z),raw:head.weights}
      const rankings={}
      for(const key of Object.keys(query)) {
        const scores=bank.map(ref=>({code:ref.code,value:cosine(query[key],ref[key])}))
        scores.sort((a,b)=>b.value-a.value)
        rankings[key]={top:scores[0].value,code:scores[0].code,gap:scores[0].value-scores[1].value}
      }
      return rankings
    }
    function eligible(original,labels) {
      return bank.filter(({code})=>labels.every((k,i)=>code['ABCD'.indexOf(original[i])]==='ABCD'[k])).map(m=>m.code)
    }
    return {rank,eligible}
  }
  return {identify}
})()
