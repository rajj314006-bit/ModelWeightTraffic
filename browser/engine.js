/*
 * Causal inference for the exact local byte-transformer architecture in
 * src/byte_model.py. The model has a single layer. Its key and value rows
 * therefore depend only on the token and its absolute position. Reusing
 * those projections for successive prefixes is mathematically exact.
 * Floating-point arithmetic may differ from CPU PyTorch near ties.
 */
const ByteModel = (() => {
  'use strict'
  const W = 128, V = 256, D = 32, H = 4
  const enc = new TextEncoder()
  const utf = new TextDecoder('utf-8', {fatal: true})
  const magic = 'bytelm-f32-v1\u0000'
  const schema = {
    'transformer.wte.weight': [256,128],
    'transformer.wpe.weight': [128,128],
    'transformer.h.0.ln_1.weight': [128],
    'transformer.h.0.ln_1.bias': [128],
    'transformer.h.0.attn.c_attn.weight': [128,384],
    'transformer.h.0.attn.c_attn.bias': [384],
    'transformer.h.0.attn.c_proj.weight': [128,128],
    'transformer.h.0.attn.c_proj.bias': [128],
    'transformer.h.0.ln_2.weight': [128],
    'transformer.h.0.ln_2.bias': [128],
    'transformer.h.0.mlp.c_fc.weight': [128,512],
    'transformer.h.0.mlp.c_fc.bias': [512],
    'transformer.h.0.mlp.c_proj.weight': [512,128],
    'transformer.h.0.mlp.c_proj.bias': [128],
    'transformer.ln_f.weight': [128],
    'transformer.ln_f.bias': [128]
  }

  async function fromBase64(text, expected) {
    if (!globalThis.crypto || !globalThis.crypto.subtle) {
      throw new Error('Secure hashing is unavailable here. Use the HTTPS preview or open the saved file in a modern browser.')
    }
    if (text.length > 1500000) throw new Error('Oversized model record.')
    const src = atob(text)
    const bytes = new Uint8Array(src.length)
    for (let i=0;i<bytes.length;i++) bytes[i] = src.charCodeAt(i)
    const hash = await crypto.subtle.digest('SHA-256', bytes)
    const actual = Array.from(new Uint8Array(hash), x=>x.toString(16).padStart(2,'0')).join('')
    if (actual !== expected) throw new Error('The selected weight bytes differ from their recorded digest.')
    const view = new DataView(bytes.buffer)
    if (utf.decode(bytes.subarray(0,magic.length)) !== magic) throw new Error('Model format differs.')
    let pos = magic.length
    const values = Object.create(null)
    for (const name of Object.keys(schema).sort()) {
      let len=view.getUint32(pos,true)
      pos+=4
      if (len !== name.length || utf.decode(bytes.subarray(pos,pos+len)) !== name) throw new Error('Tensor identity differs.')
      pos+=len
      let rank=view.getUint32(pos,true)
      pos+=4
      if (rank!==schema[name].length) throw new Error('Invalid tensor rank.')
      let size=1
      for (let k=0;k<rank;k++) {
        const dim=Number(view.getBigUint64(pos,true))
        pos+=8
        if (dim!==schema[name][k]) throw new Error('Invalid tensor shape.')
        size*=dim
      }
      let a=new Float32Array(size)
      for (let k=0;k<size;k++) {
        a[k]=view.getFloat32(pos,true)
        if (!Number.isFinite(a[k])) throw new Error('Invalid parameter.')
        pos+=4
      }
      values[name]=a
    }
    if (pos!==bytes.length) throw new Error('Unexpected extra bytes.')
    return model(values,actual)
  }

  function layerNorm(x,weight,bias) {
    let mean=0, variance=0
    const out=new Float32Array(W)
    for(let i=0;i<W;i++) mean+=x[i]
    mean/=W
    for(let i=0;i<W;i++) variance+=(x[i]-mean)**2
    const inv=1/Math.sqrt(variance/W+1e-5)
    for(let i=0;i<W;i++) out[i]=((x[i]-mean)*inv)*weight[i]+bias[i]
    return out
  }

  function project(x,w,b) {
    const output=new Float64Array(b)
    const n=output.length
    for(let i=0;i<x.length;i++) {
      const v=x[i]
      const off=i*n
      for(let k=0;k<n;k++) output[k]+=v*w[off+k]
    }
    return new Float32Array(output)
  }

  function attention(projections) {
    const last=projections[projections.length-1]
    const mixed=new Float32Array(W)
    const p=new Float64Array(projections.length)
    for(let h=0;h<H;h++) {
      const q0=h*D, k0=W+q0, v0=2*W+q0
      let max=-Infinity, sum=0
      for(let j=0;j<projections.length;j++) {
        let dot=0
        const kv=projections[j]
        for(let k=0;k<D;k++) dot+=last[q0+k]*kv[k0+k]
        p[j]=dot/Math.sqrt(D)
        if(p[j]>max) max=p[j]
      }
      for(let j=0;j<p.length;j++) {
        p[j]=Math.exp(p[j]-max)
        sum+=p[j]
      }
      for(let k=0;k<D;k++) {
        let v=0
        for(let j=0;j<p.length;j++) v+=p[j]*projections[j][v0+k]
        mixed[q0+k]=v/sum
      }
    }
    return mixed
  }

  function argmax(values) {
    let i=0
    for(let j=1;j<values.length;j++) if(values[j]>values[i]) i=j
    return i
  }
  function probabilities(values) {
    let a=new Float64Array(values.length), best=values[argmax(values)], sum=0
    for (let j=0;j<values.length;j++) {a[j]=Math.exp(values[j]-best);sum+=a[j]}
    for (let j=0;j<values.length;j++) a[j]/=sum
    return a
  }
  function tokenize(text) {
    const bytes=enc.encode(text)
    if(bytes.length<1 || bytes.length>94 || bytes.includes(10) || bytes.includes(0) || bytes.includes(2)) {
      throw new Error('Use 1 to 94 UTF-8 bytes on one line.')
    }
    return bytes
  }

  function model(values, sha256) {
    const get=k=>values['transformer.'+k]
    const projectNamed=(x,k)=>project(x,get(k+'.weight'),get(k+'.bias'))
    const norm=(x,k)=>layerNorm(x,get(k+'.weight'),get(k+'.bias'))
    const words=get('wte.weight'), positions=get('wpe.weight')
    function evaluate(text, all, steps) {
      const bytes=tokenize(text), ids=[2,...bytes,10]
      const kv=[], next=[]
      let logits, before
      for (let t=0;t<ids.length;t++) {
        let x=new Float32Array(W)
        for(let i=0;i<W;i++) x[i]=words[ids[t]*W+i]+positions[t*W+i]
        kv.push(projectNamed(norm(x,'h.0.ln_1'),'h.0.attn.c_attn'))
        if (steps ? t<bytes.length+1 : (!all && t<bytes.length-2)) continue
        const v=projectNamed(attention(kv),'h.0.attn.c_proj')
        for(let i=0;i<W;i++) x[i]+=v[i]
        const a=projectNamed(norm(x,'h.0.ln_2'),'h.0.mlp.c_fc')
        for(let i=0;i<a.length;i++) {
          const e=a[i]
          a[i]=.5*e*(1+Math.tanh(.7978845608028654*(e+.044715*e*e*e)))
        }
        const out=projectNamed(a,'h.0.mlp.c_proj')
        for(let i=0;i<W;i++) x[i]+=out[i]
        const h=norm(x,'ln_f')
        logits=new Float32Array(V)
        for(let j=0;j<V;j++) {
          let q=0
          for(let i=0;i<W;i++) q+=words[j*W+i]*h[i]
          logits[j]=q
        }
        if (steps) {
          const symbol=argmax(logits)
          if (symbol===3) return {bytes:next,stopped:true}
          next.push(symbol)
          if(next.length===steps) return {bytes:next,stopped:false}
          ids.push(symbol)
          continue
        }
        if (t<bytes.length && all) next.push(argmax(logits))
        if (t===bytes.length) before=logits
      }
      const probs=probabilities(before)
      const top=Array.from({length:V},(_,i)=>i).sort((a,b)=>probs[b]-probs[a]).slice(0,5)
      const choices=logits.subarray(65,69)
      return {length:bytes.length, next, top:top.map(byte=>({byte,p:probs[byte]})),
        route:argmax(choices), routeP:Array.from(probabilities(choices))}
    }
    function scan(text, all=false) {
      return evaluate(text,all,0)
    }
    function complete(text, steps=12) {
      if (!Number.isInteger(steps)||steps<1||steps>32) throw new Error('Use a length from 1 to 32.')
      return evaluate(text,false,steps)
    }
    return {sha256,scan,complete}
  }
  return {fromBase64}
})()
