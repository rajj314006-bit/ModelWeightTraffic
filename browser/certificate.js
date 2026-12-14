/*
 * A second, isolated proof checker. It gets the four native rows and the
 * constructed alternative, which are intentionally withheld from the learner.
 * Every determinant operation is an integer smaller than 2^53 in magnitude.
 * Scores are unbounded BigInt sums. No native kernels or external libraries.
 */
const RankCertificate = (() => {
  'use strict'
  const P=65521, D=2048, M=707, N=512, T=192, K=4, CHOICES='ABCD'
  function check(ok,message) { if(!ok)throw new Error(message) }
  const breathe=()=>new Promise(resolve=>setTimeout(resolve,0))
  async function sha(bytes) {
    const sum=await globalThis.crypto.subtle.digest('SHA-256',bytes)
    return Array.from(new Uint8Array(sum),v=>v.toString(16).padStart(2,'0')).join('')
  }
  async function unpack(base64,size,hash) {
    check(base64.length===Math.ceil(size/3)*4,'Unexpected byte count')
    const binary=atob(base64)
    check(binary.length===size,'Unexpected payload size')
    const bytes=new Uint8Array(size)
    for(let j=0;j<size;j++)bytes[j]=binary.charCodeAt(j)
    check(await sha(bytes)===hash,'Data hash mismatch')
    return new DataView(bytes.buffer)
  }
  function integer(v) {
    check(Number.isSafeInteger(v),'Non-integral scaling')
    return v
  }
  // The table retains the original row order from the experiment plan.
  // Read BF16 without the receiver's normalization or arithmetic.
  function features(view,i) {
    const x=new Int32Array(D), cell=new DataView(new ArrayBuffer(4))
    const offset=i*D
    for(let j=0;j<D;j++) {
      cell.setUint16(2,view.getUint16(2*(offset+j),true),true)
      const v=integer(cell.getFloat32(0,true)*2**25)
      check(Math.abs(v)<2**31,'Invalid input range')
      x[j]=v
    }
    return x
  }
  function weightRows(view,power) {
    return Array.from({length:K},(_,r)=>Array.from({length:D},(_,j)=>
      integer(view.getFloat32((r*D+j)*4,true)*2**power)))
  }
  function inverse(n) {
    // Euclid, with a final check in the prime field.
    let r=P,s=n,a=0,b=1
    while(s) {
      const q=Math.floor(r/s)
      ;[r,s]=[s,r-q*s]
      ;[a,b]=[b,a-q*b]
    }
    const answer=(a+P)%P
    check(answer*n%P===1,'Noninvertible pivot')
    return answer
  }
  async function determinant(matrix,progress) {
    // Transpose the Python certificate and eliminate columns of the
    // original. det(A^T)=det(A). Products of residues stay below 2^32.
    const rows=Array.from({length:M},()=>new Int32Array(M))
    for(let i=0;i<M;i++)for(let j=0;j<M;j++)
      rows[j][i]=(matrix[i][j]%P+P)%P
    let det=1
    for(let i=0;i<M;i++) {
      if(i%24===0) {
        progress('Checking independence · pivot '+(i+1)+' of '+M)
        await breathe()
      }
      let k=i
      while(k<M && rows[k][i]===0)k++
      if(k===M)return 0
      if(k!==i) {
        ;[rows[i],rows[k]]=[rows[k],rows[i]]
        det=P-det
      }
      const row=rows[i], inv=inverse(row[i])
      det=det*row[i]%P
      for(let j=i+1;j<M;j++)row[j]=(row[j]*inv)%P
      for(let k=i+1;k<M;k++) {
        const current=rows[k],mul=P-current[i]
        if(mul===P)continue
        for(let j=i+1;j<M;j++)current[j]=(current[j]+mul*row[j])%P
      }
    }
    return det
  }
  function score(rows,x) {
    const sums=rows.map(weights=>{
      let total=0n
      for(let j=0;j<D;j++)total+=x[j]*weights[j]
      return total
    })
    let win=0
    for(let j=1;j<K;j++)if(sums[j]>sums[win])win=j
    let gap=null
    for(let j=0;j<K;j++)if(j!==win) {
      const d=sums[win]-sums[j]
      gap=gap===null || d<gap ? d : gap
    }
    check(gap>0n,'Tied decision')
    return {sums,win,gap}
  }
  async function verify(stream,proof,testLabels,progress=()=>{}) {
    progress('Checking the three source arrays')
    const source=await unpack(stream.bf16,(N+T)*D*2,stream.sha256)
    const w=await unpack(proof.native,K*D*4,proof.nativeHash)
    const v=await unpack(proof.alternate,K*D*4,proof.alternateHash)
    const order=proof.order
    check(order.length===N && order.every(k=>Number.isInteger(k)&&k>=0&&k<N) &&
       new Set(order).size===N && testLabels.length===T,'Invalid feature order')
    const X=Array.from({length:N+T},(_,i)=>features(source,i))
    const small=weightRows(w,25)
    const matrix=[
      ...order.map(i=>X[i]),
      ...small.slice(0,3).map(row=>row.map((v,j)=>v-small[3][j])),
      ...X.slice(N)
    ]
    const raw=new DataView(new ArrayBuffer(M*M*8))
    for(let i=0;i<M;i++)for(let j=0;j<M;j++)raw.setBigInt64((i*M+j)*8,BigInt(matrix[i][j]),true)
    const matrixHash=await sha(raw.buffer)
    check(matrixHash===proof.matrixHash,'Integer matrix digest mismatch')
    for(let k=2;k*k<=P;k++)check(P%k!==0,'Expected a prime modulus')
    const residue=await determinant(matrix,progress)
    check(residue>0 && residue===proof.residue,'Rank certificate failed')
    const [old,other]=[w,v].map(blob=>weightRows(blob,39).map(row=>row.map(BigInt)))
    let first='',second='',minGap=null
    const counts=[0,0],errors=[0n,0n]
    for(let i=0;i<N+T;i++) {
      if(i%32===0) {
        progress('Checking exact decisions · '+i+' of '+(N+T))
        await breathe()
      }
      const x=Array.from(X[i],BigInt)
      const a=score(old,x), b=score(other,x)
      const held=Number(i>=N)
      check(a.win===(held?testLabels[i-N]:CHOICES.indexOf(stream.answers[i])),'Original winner mismatch')
      check(b.win===(a.win+held)%K,'Alternative winner mismatch')
      first+=CHOICES[a.win]
      second+=CHOICES[b.win]
      if(a.win===b.win)counts[held]++
      for(const gap of [a.gap,b.gap])if(minGap===null||gap<minGap)minGap=gap
      for(let j=0;j<K;j++) {
        const d=b.sums[(j+held)%K]-a.sums[j]
        const delta=d<0n?-d:d
        if(delta>errors[held])errors[held]=delta
      }
    }
    return {matrixHash,residue,counts,first,second,minGap:String(minGap),errors:errors.map(String)}
  }
  return {verify}
})()
