;(() => {
  'use strict'
  const $ = id => document.getElementById(id)
  const D = JSON.parse($('measurements').textContent)
  const num = n => n.toLocaleString('en-US')
  const pct = (q, digits=1) => q === 1 ? '100%' : (q * 100).toFixed(digits)+'%'
  const cos = (q, digits=4) => Math.max(-1,Math.min(1,q)).toFixed(digits).replace('-','−')
  const count = (v,n) => num(v)+' / '+num(n)
  const val = (id,v) => { $(id).textContent=v }
  const el = (k,cl,t) => {
    const e=document.createElement(k)
    if(cl) e.className=cl
    if(t!==undefined) e.textContent=t
    return e
  }
  function badge(id, text, variant='') {
    val(id,text)
    $(id).className='tag '+variant
  }
  function row(id, entries) {
    const tr=el('tr')
    const keys=$(id).closest('table').querySelectorAll('th')
    for(const [i,v] of entries.entries()) {
      const cell=el('td','',v)
      cell.dataset.caption=keys[i].textContent
      tr.append(cell)
    }
    $(id).append(tr)
  }
  function meter(v,alt=false) {
    const e=el('div','track'), b=el('div',alt?'fill alt':'fill')
    b.style.width=100*Math.max(0,Math.min(1,v))+'%'
    e.setAttribute('aria-hidden','true')
    e.append(b)
    return e
  }
  function bars(id,items) {
    const box=$(id)
    box.replaceChildren()
    for(const [label,v,text,alt] of items) {
      const bar=el('div'), head=el('div','rowlabel')
      head.append(el('span','',label),el('strong','',text))
      bar.append(head,meter(v,alt))
      box.append(bar)
    }
  }
  function svg(tag,atts={},txt='') {
    const e=document.createElementNS('http://www.w3.org/2000/svg',tag)
    for(const [k,v] of Object.entries(atts)) e.setAttribute(k,String(v))
    if(txt!=='')e.textContent=txt
    return e
  }
  function plot(id,items,ticks,focus,description) {
    const area=$(id), w=area.clientWidth
    if(w===0)return
    const steps=ticks===null
    const h=steps?176:230, top=20, bottom=h-(steps?11:30)
    const xmax=items[0].length-1
    const pad=steps?(w-22)/16:12
    const L=steps?22+pad:37, R=w-pad
    const x=i=>L+i/xmax*(R-L), y=v=>bottom-(bottom-top)*v
    const doc=svg('svg',{width:w,height:h,viewBox:'0 0 '+w+' '+h,role:'img','aria-label':description})
    const line=(x1,y1,x2,y2,stroke,extra={})=>doc.append(svg('line',{x1,y1,x2,y2,stroke,...extra}))
    const note=(x,y,txt,anchor='start')=>doc.append(svg('text',{x,y,fill:'#52676c','text-anchor':anchor,'font-size':11.5},txt))
    for(const level of [1,.75,.5,.25,0]) {
      line(L,y(level),R,y(level),'#dce5e2')
      if(level===.25 || level===.75) continue
      note(0,y(level)+4,steps?level.toFixed(1):level*100+'%')
    }
    line(x(focus),top-5,x(focus),bottom,'#779c96',{'stroke-dasharray':'3 4'})
    if(!steps) {
      for(const i of ticks) note(x(i),h-8,num(i),'middle')
      note(x(focus),10,'Event 257','middle')
    }
    for(let j=1;j>=0;j--) {
      const series=items[j], color=j===0?'#008573':'#c25524'
      const points=series.map((v,i)=>[x(i),y(v)])
      const d=points.map(([a,b],i)=>i===0?'M'+a+' '+b:steps?'L'+a+' '+b:'H'+a+'V'+b).join(' ')
      doc.append(svg('path',{d,fill:'none',stroke:color,'stroke-width':steps?2.35:(j?4:2.35),'stroke-linejoin':'round','stroke-linecap':'round','stroke-opacity':steps||!j?1:.74}))
      if(steps) {
        for(const [k,[cx,cy]] of points.entries()) {
          const dot=svg('circle',{cx,cy,r:(focus===k?5.3:3.2)+(j===1?1:0),stroke:color,'stroke-width':focus===k?2.6:1.8,fill:focus===k?color:'#fff'})
          dot.append(svg('title',{},'Update '+updates[k]+' · '+(j?('next-byte agreement '+pct(series[k])):('pooled cosine '+cos(series[k],6)))))
          doc.append(dot)
        }
      }
    }
    area.replaceChildren(doc)
  }
  const route=k=>'ABCD'[k]+' · '+['Billing','Delivery','Technical','Returns'][k]
  const updates=[0,16,64,112,127,128,129,144]
  const keyAt=n=>'base_'+String(n).padStart(3,'0')
  const states=updates.map(n=>D.cases[keyAt(n)])
  let step=5, active=null, counter=0
  const titles={alternate_128:'Different seed',permuted:'Reordered units',decoded:'Theta-3B reconstruction',refined:'Refined reconstruction'}
  const details={
    alternate_128:'The examples, order and update count are the same. Initialization uses seed 432 in place of the original 431. Neither this update nor any other in that run matched the release.',
    permuted:'The 512 hidden units of the feed-forward layer were reordered, with the corresponding inverse change in the next projection. The mathematical function is preserved.',
    decoded:'Theta encoded every parameter of the release. It then decoded the latent tokens into a blank template carrying the same tensor names, dimensions and types.',
    refined:'Ten Adam updates moved the latent tokens to minimize reconstruction error using the original weights. The decoder stayed fixed. This requires access to the release.'
  }
  function drawFormation() {
    const r=states[step]
    plot('curve',[states.map(o=>o.mean),states.map(o=>o.matching_bytes/o.n_bytes)],null,step,
      'At update '+updates[step]+', pooled Theta cosine is '+cos(r.mean,6)+' and next-byte agreement is '+pct(r.matching_bytes/r.n_bytes)+'. The reference is update 128.')
  }
  const byteName=b=>b===32?'Space':b===10?'LF':b>=33&&b<=126?String.fromCharCode(b):'0x'+b.toString(16).padStart(2,'0').toUpperCase()
  function warn(error) {
    $('probe-readout').hidden=true
    $('input-error').hidden=false
    val('input-error',error.message || String(error))
  }
  function probe() {
    if(!active) return
    const text=$('probe').value
    val('length',new TextEncoder().encode(text).length+' / 94 bytes')
    try {
      const out=active.scan(text)
      $('input-error').hidden=true
      $('byte-bars').replaceChildren()
      for(const {byte,p} of out.top) {
        const e=el('div','bytebar')
        const name=el('code','',byteName(byte))
        name.title='Byte '+byte
        e.append(name,meter(p),el('span','',pct(p)))
        $('byte-bars').append(e)
      }
      val('route',route(out.route))
      $('probe-readout').hidden=false
    } catch(error) {warn(error)}
  }
  async function selectState() {
    const seq=++counter
    const choice=$('checkpoint-kind').value, timeline=choice==='timeline'
    const n=updates[step], key=timeline?keyAt(n):choice, r=D.cases[key]
    for(const [j,b] of [...$('steps').children].entries()) b.setAttribute('aria-pressed',j===step?'true':'false')
    $('trajectory').hidden=!timeline
    $('alt-summary').hidden=timeline
    val('state-name',timeline?'Update '+n:titles[choice])
    badge('state-badge','Checking weights')
    active=null
    $('probe').disabled=true
    $('probe-readout').hidden=true
    $('input-error').hidden=true
    val('hash-target',D.target)
    val('hash-value','Checking…')
    if(timeline) drawFormation()
    else {
      val('alt-description',details[choice])
      bars('alt-bars',[
        ['Raw weight cosine',r.raw_cosine,cos(r.raw_cosine,6)],
        ['Next-byte matches',r.matching_bytes/r.n_bytes,count(r.matching_bytes,r.n_bytes),true],
        ['Queue matches',r.matching_letters/r.n_labels,count(r.matching_letters,r.n_labels),true]
      ])
    }
    val('w-cos',cos(r.raw_cosine,5))
    val('byte-rate',pct(r.matching_bytes/r.n_bytes))
    val('route-rate',r.matching_letters+'/'+r.n_labels)
    const bytes=num(r.n_bytes-r.matching_bytes), letters=num(r.n_labels-r.matching_letters)
    const proof=bytes+' of '+num(r.n_bytes)+' next-byte choices and '+letters+' of 192 route choices differed from the reference.'
    let note
    if (timeline && n===128) note='This is the only update with all 247,680 parameters matching the target. All 12,884 next-byte choices and 192 route choices agree. Move one update back or forward to see how quickly that changes.'
    else if(timeline) note='At update '+n+', pooled Theta cosine is '+cos(r.mean,6)+'. '+proof
    else if(choice==='permuted') note='A different digest still gave all the same tested choices. Reordering the hidden units lowered the raw weight cosine to '+cos(r.raw_cosine)+' without changing the function in exact arithmetic.'
    else if(choice==='alternate_128') note=proof+' Knowing the messages and number of updates left the initialization undetermined.'
    else if(choice==='refined') note='Refinement moved next-byte agreement from '+pct(D.cases.decoded.matching_bytes/r.n_bytes)+' to '+pct(r.matching_bytes/r.n_bytes)+'. '+proof
    else note=proof+' A high weight cosine alone cannot establish behavioral equivalence.'
    val('formation-note',note)
    const check=D.engine[key]
    val('engine-note','For this state the JavaScript engine reproduced '+num(check.raw_matches)+' of '+num(check.n_bytes)+' PyTorch next-byte choices and '+check.letter_matches+' of 192 route choices. Floating-point rounding can settle a close tie differently. All charts use the PyTorch results.')
    try {
      const model=await ByteModel.fromBase64($('weights-'+key).textContent.trim(),r.sha256)
      if(seq!==counter)return
      active=model
      const ok=model.sha256===D.target
      badge('state-badge',ok?'Exact match':'Different weights',ok?'good':'changed')
      val('hash-value',model.sha256)
      $('probe').disabled=false
      probe()
    } catch(error) {
      if(seq!==counter)return
      badge('state-badge','Unverified','changed')
      val('hash-value','Unable to verify this selection')
      warn(error)
    }
  }
  if(!D.cases.refined) $('checkpoint-kind').querySelector('[value="refined"]').remove()
  for(const [j,n] of updates.entries()) {
    const b=el('button','',n)
    b.type='button'
    b.setAttribute('aria-label','Update '+n)
    b.addEventListener('click',()=>{step=j;selectState()})
    $('steps').append(b)
  }
  $('probe').addEventListener('input',probe)
  $('checkpoint-kind').addEventListener('change',selectState)
  const reference=D.readouts.ABCD.at(-1)
  function grid(id,sample) {
    const tile=el('div','heat')
    tile.setAttribute('aria-hidden','true')
    for(const [i,line] of sample.entries()) {
      tile.append(el('b','','ABCD'[i]))
      for(const v of line) {
        const cell=el('i')
        cell.style.background='rgba('+(v>=0?'0,130,110,':'187,73,20,')+Math.min(1,.05+.95*Math.abs(v))+')'
        tile.append(cell)
      }
    }
    $(id).replaceChildren(tile)
  }
  function selected() {return D.readouts[$('policy').value][+$('number').value]}
  function example() {
    const i=+$('example').value, query=D.examples[i], r=selected()
    val('ticket',query.text)
    $('ticket-results').replaceChildren()
    row('ticket-results',['SmolLM3 service',route(query.actual)])
    row('ticket-results',['Original head',route(reference.outputs[i])])
    row('ticket-results',['Selected head',route(r.outputs[i])])
    const code=$('policy').value
    if(code!=='null')row('ticket-results',['Selected reply rule',route('ABCD'.indexOf(code[query.actual]))])
  }
  function behavior() {
    const r=selected(), policy=$('policy').value, same=r.sha256===reference.sha256
    val('number-label',r.events)
    $('number').setAttribute('aria-valuetext',r.events+' training pairs')
    badge('prefix-status',same?'Exact head match':'Different weights',same?'good':'changed')
    grid('fitted-grid',r.sample)
    val('pooled',cos(r.pooled))
    val('ordered',cos(r.ordered))
    val('raw',cos(r.raw))
    const checks=[
      ['Same as original head',r.matches/192,count(r.matches,192)],
      ['Same as original service',r.teacher/192,count(r.teacher,192),true]
    ]
    if(policy!=='null' && policy!=='ABCD') {
      const aligned=D.examples.filter((q,i)=>policy[q.actual]==='ABCD'[r.outputs[i]]).length
      checks.push(['Same as selected rule',aligned/192,count(aligned,192)])
    }
    bars('compare-bars',checks)
    example()
    let message
    if (same) message='The local head matches the reference fitted on these same 512 pairs. Both reproduce 182 of 192 service decisions on new topics. The service’s own output rows have a different digest.'
    else if (r.events===512 && policy==='BCDA') message='Rotating the answer letters moves every row to a new position. The mean Theta embedding still has cosine '+cos(r.pooled)+', yet all 192 decisions change. The ordered comparison preserves the row positions.'
    else if (r.events===512 && policy==='BACD') message='Swapping A and B leaves predictions of C and D alone. It changes '+(192-r.matches)+' of 192 decisions. The pooled Theta cosine stays at '+cos(r.pooled)+'.'
    else if (policy==='null') message='These answers were shuffled across training tickets. They preserve the overall label counts at 512 while breaking the request-to-answer relation. The selected head matches '+r.teacher+' of 192 original service decisions.'
    else message='With '+r.events+' training pairs, this readout agrees with '+r.matches+' of 192 decisions from the final original head. Its agreement with the service is '+pct(r.teacher/192)+'. Neither measurement establishes weight identity.'
    val('behavior-note',message)
  }
  for(const [i,q] of D.examples.entries()) $('example').append(new Option(String(i+1).padStart(3,'0')+'   '+q.text,String(i)))
  $('example').value=String(Math.max(0,D.examples.findIndex((q,i)=>q.actual!==reference.outputs[i])))
  let search
  function identify(fresh,mode,labels) {
    if(!search)search=CatalogSearch.identify(D.search)
    const ranks=search.rank(fresh)
    $('catalog-table').replaceChildren()
    for(const [key,caption] of [['mean','Pooled Theta'],['ordered','Ordered Theta'],['raw','Raw weights']]) {
      const v=ranks[key]
      const n=mode==='null'?null:D.examples.filter((q,i)=>v.code[D.search.predictions[i]]===mode[q.actual]).length
      row('catalog-table',[caption,v.code,cos(v.top),cos(v.gap,5),n===null?'—':n+'/192'])
    }
    val('catalog-result',mode==='null'?'A shuffle has no specified rule on new tickets. Each of these three forced rankings still returns a candidate.':('The simulated mapping is '+mode+'. Reply matches compare the selected reference head with this rule on 192 new tickets. A correct mapping still inherits that reference head’s errors.'))
    const keep=search.eligible(D.stream.answers,labels)
    val('paired-result',keep.length===0?'None of the 24 mappings fits all these paired answers. The receiver abstains.':keep.length===1?('Only '+keep[0]+' fits the paired answers. This identifies a rule within this closed family. It cannot identify the underlying model.'):keep.length+' mappings still fit. The receiver needs more evidence to choose one.')
  }
  const receiver=ReadoutReceiver.init(D.stream)
  const paint=()=>new Promise(resolve=>setTimeout(resolve,0))
  let version=0, playing=false, timer=null, initialized=false
  function stop() {
    clearTimeout(timer)
    playing=false
    val('play','Play 8 → 512')
  }
  async function calculate() {
    if($('behavior').hidden)return
    initialized=true
    const ticket=++version, expected=selected(), mode=$('policy').value
    const current=()=>ticket===version
    behavior()
    val('reader-status','Replaying '+expected.events+' pairs and computing the weight matrix…')
    val('local-head','Computing…')
    val('reference-head',reference.sha256)
    try {
      $('catalog-table').replaceChildren()
      val('catalog-result','Waiting for verified weights…')
      val('paired-result','Checking pairs…')
      const simulation=ReadoutReceiver.replay(D.stream,mode,expected.events)
      const display=simulation.last
      val('last-frame',display.ticket+'  → '+display.queue)
      val('last-event','Event('+display.event.sequence+', “'+display.event.feature_key+'”, '+display.event.answer+')')
      val('last-request',display.q)
      val('last-reply',display.r)
      const fresh=await receiver.run(mode,expected.events,async()=>{
        await paint()
        if(!current())throw new Error('Superseded selection')
      })
      if(!current())return
      val('local-head',fresh.sha256)
      const agree=fresh.outputs.filter((v,i)=>v===expected.outputs[i]).length
      if(expected.sha256!==fresh.sha256 || agree!==192) {
        val('reader-status','Local computation differed from the recording. '+agree+' of 192 predictions agree. The figures below show the recording.')
        val('catalog-result','No matching local record for a live comparison.')
        val('paired-result','Comparison unavailable')
        stop()
        return
      }
      identify(fresh,mode,simulation.labels)
      const exact=fresh.sha256===reference.sha256
      const sample=Array.from({length:4},(_,i)=>D.columns.map(j=>fresh.weights[i*2048+j]/D.scale))
      grid('fitted-grid',sample)
      badge('prefix-status',exact?'Exact head match':'Different weights',exact?'good':'changed')
      val('reader-status','The browser fitted 8,192 weights. All weights and 192 predictions match the Python run for this setting.')
      if(playing && +$('number').value<6) {
        timer=setTimeout(()=>{
          if(!current()||!playing)return
          $('number').value=String(+$('number').value+1)
          calculate()
        },1550)
      } else stop()
    } catch(error) {
      if(!current())return
      stop()
      val('reader-status',error.message+' The figures below show the recording.')
      val('local-head','Unavailable')
      val('catalog-result','Live comparison unavailable')
      val('paired-result','Comparison unavailable')
    }
  }
  $('play').addEventListener('click',()=>{
    if(playing) {
      stop()
      if(+$('number').value<6)val('play','Resume')
      return
    }
    const resume=$('play').textContent==='Resume'
    playing=true
    val('play','Pause')
    $('number').value=resume?String(Math.min(6,+$('number').value+1)):'0'
    calculate()
  })
  $('number').addEventListener('input',()=>{stop();calculate()})
  $('policy').addEventListener('change',()=>{stop();calculate()})
  $('example').addEventListener('change',example)
  grid('original-grid',reference.sample)
  for(const t of D.tests) row('access-table',[t.label,t.main+'/192',t.ambiguous+'/64',t.external+'/864',pct(t.mean)])
  const explanations={
    fixed:'Both monitors stayed quiet on these unchanged orders. The replays reuse the same tickets, so the observed zero alerts cannot establish a production false-alarm rate.',
    rename_all:'All four reply codes moved. Both monitors caught the change quickly. In this run only the answer mapping changed and the pretrained weights stayed fixed.',
    swap_AB:'The switch affected only A and B. Separating errors by predicted queue caught the swap in every order. The overall monitor missed most of the swaps.',
    prompt_codes:'A revised prompt asked for different output codes. Both monitors noticed. This would be a misleading signal of a change in the checkpoint itself.',
    prompt_departments:'After aligning the new codes to their original meaning, neither monitor alerted. On the 192 new tickets the same prompt change still altered 45 department decisions. A quiet monitor can miss meaningful shifts.'
  }
  function distribution(times) {
    const z=Array(513).fill(0)
    for(const v of times) if(v) z[v]++
    let total=0
    return z.map(n=>(total+=n)/times.length)
  }
  function drift() {
    const scenario=$('scenario').value, r=D.alerts[scenario]
    const a=r.mixture,b=r.aggregate
    plot('alarm-plot',[distribution(a.all),distribution(b.all)],[1,128,257,384,512],257,
        'Fraction of replays with an alert by request. '+a.count+' of 256 alerted using the mixed rule and '+b.count+' using the overall rule.')
    $('alerts-table').replaceChildren()
    for(const [title,v] of [['By queue + overall',a],['Overall only',b]]) {
      row('alerts-table',[title,v.count+'/256',v.median===null?'No alert':num(v.median)+' replies'])
    }
    val('drift-note',explanations[scenario])
  }
  function cut() {
    const r=D.cuts[+$('cut').value]
    val('cut-label',r.cut)
    $('cut').setAttribute('aria-valuetext',r.cut+' replies')
    bars('cut-bars',[
      ['Last 64 pairs',r.recent/192,count(r.recent,192)],
      ['All pairs so far',r.all/192,count(r.all,192),true]
    ])
  }
  $('scenario').addEventListener('change',drift)
  $('cut').addEventListener('input',cut)
  const file=D.transfer
  for(let i=0;i<file.tensors;i++) $('tensor-grid').append(el('span'))
  val('file-hash',file.sha256)
  val('root-hash',file.root)
  $('bytes').max=file.progress.length-1
  function receipt() {
    const idx=+$('bytes').value, [bytes,tensors]=file.progress[idx]
    const ok=bytes===file.size && tensors===file.tensors
    val('bytes-label',!bytes?'0 B':(bytes/1e9).toFixed(3)+' GB')
    $('bytes').setAttribute('aria-valuetext',num(bytes)+' bytes and '+tensors+' tensor ranges')
    badge('receipt-status',ok?'Verified file':bytes?'Provisional':'Waiting',ok?'good':'')
    for(const [i,cell] of [...$('tensor-grid').children].entries()) {
      cell.className=i<tensors?(ok?'verified':'provisional'):''
    }
    val('tensor-count',count(tensors,file.tensors))
    $('tensor-grid').setAttribute('aria-label',tensors+' out of '+file.tensors+' tensor ranges complete')
    val('receipt-message',ok?'After '+num(file.reads)+' reads, the final size and SHA-256 matched the pinned release.':num(file.size-bytes)+' bytes remain. The receiver waits for the complete file before accepting it.')
  }
  const faults={
    delivered:'The complete file matched the recorded length and SHA-256. The reader accepted the tensor.',
    one_bit:'The byte length stayed the same. The SHA-256 changed, so the reader rejected the file before parsing it.',
    prefix:'The transfer ended 13 bytes early. The reader did not accept a partial tensor.',
    extended:'The reader stopped when the byte count exceeded the approved size.',
    other_packaging:'The tensor has the same values, but the file packaging differs. The reader rejected it under the original file manifest.',
    separately_approved_packaging:'The second packaging passed its own approved manifest. Its canonical tensor digest matches the first packaging.'
  }
  function damage() {
    const k=$('damage').value, q=file.fixture[k], ok=q.state==='match'
    val('delivery-result',({match:'Accepted',mismatch:'Rejected',incomplete:'Incomplete'})[q.state])
    $('delivery-result').classList.toggle('bad',!ok)
    val('delivery-note',faults[k])
  }
  $('bytes').addEventListener('input',receipt)
  $('damage').addEventListener('change',damage)
  for(const item of D.sources) {
    const a=el('a')
    a.href=item.href
    a.rel='noopener noreferrer'
    a.target='_blank'
    a.append(el('small','',item.key),el('span','',item.title))
    $('papers').append(a)
  }
  if(location.protocol==='file:' || !D.showDownloads) {
    document.querySelectorAll('[data-online],[data-report]').forEach(e=>{e.hidden=true})
    document.querySelector('.offline-label').hidden=false
  }
  let currentSubjects=null, busy=false
  const writing=D.writing
  function symbols(id,values) {
    const host=$(id)
    host.replaceChildren()
    const accessible=[]
    for(let i=0;i<12;i++) {
      const value=values[i]
      const label=value===undefined?'':value===32?'·':value>32&&value<127?String.fromCharCode(value):value.toString(16).padStart(2,'0')
      const e=el('span',value===undefined?'empty':(label.length===2?'hex':''),label)
      if(value!==undefined){e.title='Byte '+value;accessible.push(byteName(value))}
      host.append(e)
    }
    host.setAttribute('aria-label',accessible.join(' ')||'Stopped immediately')
  }
  function writingError(err) {
    val('subject-alert',err.message)
    $('subject-alert').hidden=false
    $('subject-output').hidden=true
  }
  function completeSubject() {
    if(!currentSubjects)return
    const text=$('subject-input').value
    val('subject-size',new TextEncoder().encode(text).length+' / 94 bytes')
    try {
      const b=currentSubjects[0].complete(text).bytes
      const d=currentSubjects[1].complete(text).bytes
      symbols('subject-base',b)
      symbols('subject-decoded',d)
      const k=D.examples.findIndex(q=>q.text===text)
      $('subject-id').value=k<0?'new':String(k)
      $('service-sample').hidden=k<0
      if(k>=0)val('subject-answer',writing.answers[k]||'The service stopped immediately.')
      let j=0
      while(j<b.length&&j<d.length&&b[j]===d[j])j++
      const msg=(j===b.length&&j===d.length)?'These continuations agree.':'The two local continuations first differ at byte '+(j+1)+'.'
      val('subject-local',msg+(k<0?' SmolLM3 has no recorded answer for this new input.':''))
      $('subject-output').hidden=false
      $('subject-alert').hidden=true
    } catch(err) {writingError(err)}
  }
  function sampleSubject() {
    const key=$('subject-id').value
    if(key==='new') {
      $('subject-input').value=''
      $('subject-input').focus()
      $('subject-output').hidden=true
      $('subject-alert').hidden=true
      val('subject-size','0 / 94 bytes')
      return
    }
    $('subject-input').value=D.examples[+key].text
    completeSubject()
  }
  async function startWriting() {
    if(!writing||currentSubjects||busy)return
    busy=true
    $('subject-id').disabled=true
    $('subject-input').disabled=true
    $('subject-output').hidden=true
    const v=writing.measured.results,bytes=writing.measured.n_bytes
    const tests=[
      ['Receiver',v.receiver],['One training byte changed',v.changed],['Theta reconstruction',v.decoded],
      ['Unrelated request',v.wrong_request],['Answer n-gram',v.ngram],['Nearest ticket',v.nearest]
    ]
    $('writing-table').replaceChildren()
    for(const [label,r] of tests)row('writing-table',[label,r.matching_bytes===undefined?'—':pct(r.matching_bytes/bytes),r.to_service.exact+'/192'])
    function evaluate(id,k,n) {
      bars(id,[
        ['Same next byte',k/bytes,count(k,bytes)],
        ['Same generated prefix',n/192,count(n,192),true]
      ])
    }
    evaluate('subject-teacher-bars',v.receiver.matching_bytes,v.receiver.to_service.exact)
    evaluate('subject-release-bars',v.decoded.matching_release_bytes,v.decoded.to_release.exact)
    val('subject-note','The receiver matched all 192 prefixes from the local release. '+(v.receiver.to_service.exact===0?'None matched SmolLM3.':v.receiver.to_service.exact+' matched SmolLM3.')+' Matching the local weights tells us which local model formed. It gives no guarantee of copying the teacher.')
    if(writing.audit) val('subject-overlap','Only '+writing.audit.test_prefix_seen_in_training+' test prefixes had appeared in training. Repeating the most common training prefix without reading the request matched '+writing.audit.modal_prefix_test_hits+'/192. This follow-up shows how a repeated phrase can score well on exact matching.')
    val('subject-forms','The receiver hit its 247,680-parameter target at update 192. It checked every state from initialization through 12 passes. Changing one byte in a single training reply and replaying that altered record on every pass prevented an exact match.')
    try {
      currentSubjects=await Promise.all(['release','decoded'].map(name=>ByteModel.fromBase64($('weights-subject-'+name).textContent.trim(),v[name].sha256)))
      val('subject-ref-hash',currentSubjects[0].sha256)
      val('subject-new-hash',currentSubjects[1].sha256)
      val('subject-js-note','For this text task, the JavaScript checks matched '+writing.verification.release+'/192 release prefixes and '+writing.verification.decoded+'/192 reconstructed prefixes from PyTorch. Floating-point ties may resolve differently on other machines.')
      $('subject-id').disabled=false
      $('subject-input').disabled=false
      sampleSubject()
    } catch(err) {currentSubjects=null;writingError(err)}
    finally {busy=false}
  }
  if(writing) {
    for(const [i,q] of D.examples.entries())$('subject-id').append(new Option(String(i+1).padStart(3,'0')+'   '+q.text,String(i)))
    $('subject-id').append(new Option('Enter a new request','new'))
    $('subject-id').addEventListener('change',sampleSubject)
    $('subject-input').addEventListener('input',completeSubject)
  }
  if(!writing) {
    $('writing').remove()
    document.querySelector('nav a[href="#writing"]').remove()
  }
  const sections=[...document.querySelectorAll('main > section')]
  const nav=[...document.querySelectorAll('nav a')]
  function show(hash=location.hash) {
    const idx=nav.findIndex(a=>a.hash===hash), current=idx===-1?0:idx
    for(const [i,section] of sections.entries()) {
      section.hidden=i!==current
      if(current===i)nav[i].setAttribute('aria-current','page')
      else nav[i].removeAttribute('aria-current')
    }
    if(current===1 && !initialized)calculate()
    if(current!==1)stop()
    if(current===0) drawFormation()
    if(current===2)drift()
    if(current===4)startWriting()
  }
  for(const link of [...nav,document.querySelector('.wordmark')]) link.addEventListener('click',e=>{
    if(e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button!==0)return
    e.preventDefault()
    if(link.hash!==location.hash)history.pushState(null,'',link.hash)
    show()
    if(link.classList.contains('wordmark'))window.scrollTo(0,0)
    else if($('experiment').getBoundingClientRect().top<0)$('experiment').scrollIntoView()
  })
  for(const link of document.querySelectorAll('[href="#experiment"]')) link.addEventListener('click',e=>{
    e.preventDefault()
    $('experiment').scrollIntoView()
    document.querySelector('nav a[aria-current]').focus({preventScroll:true})
  })
  let certificate=null
  function inspectWitness() {
    if(!certificate)return
    const train=$('proof-split').value==='train'
    const picker=$('proof-index')
    const n=train?512:192
    picker.max=n
    const idx=Number(picker.value)-1
    const i=train?idx:idx+512
    val('proof-counter',count(idx+1,n))
    val('proof-text',train ? JSON.parse(D.stream.requests[idx]).ticket : D.examples[idx].text)
    const titles={A:'A · Billing',B:'B · Delivery',C:'C · Technical support',D:'D · Returns'}
    val('proof-native',titles[certificate.first[i]])
    val('proof-alternate',titles[certificate.second[i]])
    $('proof-alternate').classList.toggle('differs',certificate.first[i]!==certificate.second[i])
  }
  $('proof-split').addEventListener('change',()=>{
    $('proof-index').value='1'
    inspectWitness()
  })
  $('proof-index').addEventListener('input',inspectWitness)
  $('proof-start').addEventListener('click',async()=>{
    stop()
    const run=$('proof-start'),panel=$('proof-result')
    panel.hidden=true
    run.disabled=true
    certificate=null
    try {
      certificate=await RankCertificate.verify(
        D.stream,D.rankProof,D.examples.map(r=>r.actual),msg=>val('proof-progress',msg)
      )
      val('proof-training',count(certificate.counts[0],512))
      val('proof-new',count(certificate.counts[1],192))
      val('proof-det',num(certificate.residue))
      inspectWitness()
      val('proof-progress','Verified all 704 pairs and the rank certificate.')
      run.textContent='Run again'
      panel.hidden=false
    } catch(error) {
      val('proof-progress','Could not verify the data. '+error.message)
    } finally {
      run.disabled=false
    }
  })

  window.addEventListener('popstate',()=>show())
  const fit=new ResizeObserver(()=>{if(!$('formation').hidden)drawFormation();if(!$('drift').hidden)drift()})
  fit.observe($('curve'))
  fit.observe($('alarm-plot'))
  selectState()
  behavior()
  cut()
  receipt()
  damage()
  show()
})()
