
(() => {
  "use strict";
  const byId = id => document.getElementById(id);
  const put = (id,value) => {byId(id).textContent = value};
  const num = x => x.toLocaleString("en-US");
  const bytes = n => num(n)+" bytes";
  const mb = n => (n/1e6).toFixed(n<1e9 ? 1 : 0)+" MB";
  const pct = n => n.toFixed(1)+"%";
  const fmt = n => n.toFixed(3);
  const mean = xs => xs.reduce((a,b) => a+b, 0) / xs.length;
  const all = selector => Array.from(document.querySelectorAll(selector));
  const on = (id,fn) => byId(id).addEventListener("input",fn);
  const pressed = (btn,yes) => btn.setAttribute("aria-pressed", String(yes));
  const addChoice = (id,items) => items.forEach(value => {
    const option = document.createElement("option");
    option.value = value; option.textContent = value;
    byId(id).appendChild(option);
  });

  all("nav button").forEach(tab => {
    tab.addEventListener("click", () => {
      all("nav button").forEach(el => el.removeAttribute("aria-current"));
      tab.setAttribute("aria-current","page");
      all(".panel").forEach(el => {el.hidden = tab.dataset.page !== el.id});
    });
  });

  const labels = ["A · Billing", "B · Delivery", "C · Technical", "D · Returns"];
  let selection = DATA.curves.public.at.findIndex(v => v>11);
  const cells = DATA.probes.map((text,index) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.addEventListener("click",() => chooseCell(index,false));
    btn.addEventListener("keydown",event => {
      const width = getComputedStyle(byId("matrix")).gridTemplateColumns.split(" ").length;
      const delta = {ArrowLeft:-1,ArrowRight:1,ArrowUp:-width,ArrowDown:width}[event.key];
      if (delta) {event.preventDefault(); chooseCell(index+delta,true)}
    });
    byId("matrix").appendChild(btn);
    return btn;
  });
  function chooseCell(index,focus) {
    selection = (index+cells.length)%cells.length;
    proof();
    if (focus) cells[selection].focus();
  }
  const coverage = (rule,limit) => {
    const {positions,at} = DATA.curves[rule];
    return at.filter(i => positions[i]<=limit).length;
  };
  function proof() {
    const limit = Number(byId("budget").value);
    const rule = byId("order").value;
    const {positions,at} = DATA.curves[rule];
    const n = coverage(rule,limit);
    put("certCount",n); put("certPct",pct(100*n/cells.length));
    put("byteCount",bytes(limit));
    cells.forEach((btn,i) => {
      const safe = positions[at[i]]<=limit;
      btn.className = safe ? "certain" : "";
      btn.tabIndex = i===selection ? 0 : -1;
      pressed(btn,i===selection);
      btn.setAttribute("aria-label","Request "+(i+1)+(safe ? ", certified" : ", uncertain"));
    });
    put("itemNum", "Request "+(selection+1)+" / "+cells.length);
    put("message", "“"+DATA.probes[selection]+"”");
    const first = positions[at[selection]];
    put("answer",labels[DATA.truth[selection]]);
    put("gold",labels[DATA.gold[selection]]);
    put("current",first<=limit ? "Strict winner" : "Unresolved");
    put("firstSafe",bytes(first));
    put("comparison","At this budget, natural order certifies "+coverage("natural",limit)+
      " answers. The fixed public order certifies "+coverage("public",limit)+
      " and input-specific requests certify "+coverage("adaptive",limit)+".");
    all("#jumps button").forEach(btn => pressed(btn,Number(btn.dataset.value)===limit));
  }
  on("budget",proof); on("order",proof);
  all("#jumps button").forEach(b => b.addEventListener("click",() => {byId("budget").value=b.dataset.value; proof()}));
  byId("prev").addEventListener("click",() => chooseCell(selection-1,false));
  byId("next").addEventListener("click",() => chooseCell(selection+1,false));
  proof();

  let stage=1;
  function fileCheck() {
    const t=DATA.transfers[Number(byId("source").value)];
    const n=[t.header,t.prefix,t.bytes][stage];
    const match=t.status==="byte_match";
    put("service",t.service+" · "+(t.label.endsWith(".gguf")?"GGUF":"Safetensors"));
    put("fileState",["Possible weights","Candidate found",match?"File matches":"Digest mismatch"][stage]);
    put("fileDetail",[
      "This header is consistent with a supported file format. No identity is established.",
      "A local sample matches "+t.label+". The rest of the file is still unknown.",
      match ? "All bytes match the local reference for "+t.label+"." :
        "The very last bit changed. The earlier candidate failed the complete file check."
    ][stage]);
    put("read",num(n));put("total",num(t.bytes));
    put("fraction",stage===2 ? "100%" : (100*n/t.bytes).toPrecision(3)+"%");
    put("digest",stage===2 ? t.digest : "Waiting for the complete file");
    all("#eventline button").forEach(b => pressed(b,Number(b.dataset.event)===stage));
  }
  on("source",() => {stage=1;fileCheck()});
  all("#eventline button").forEach(b => b.addEventListener("click",() => {stage=Number(b.dataset.event);fileCheck()}));
  fileCheck();

  const NS="http://www.w3.org/2000/svg";
  function vector(parent,tag,attrs,txt) {
    const el=document.createElementNS(NS,tag);
    Object.keys(attrs).forEach(k => el.setAttribute(k,attrs[k]));
    if (txt!==undefined) el.textContent=txt;
    parent.appendChild(el);
    return el;
  }
  addChoice("size",DATA.sizes);
  byId("size").selectedIndex=3;
  function forecast() {
    const offset=24*byId("size").selectedIndex;
    const sample=Number(byId("step").value);
    const series=DATA.forecasts[byId("rows").value][byId("estimator").value];
    const obs=DATA.actual.slice(offset,offset+24);
    const pred=series.slice(offset,offset+24);
    put("trainingStep",num(DATA.steps[sample]));
    put("actualLoss",fmt(obs[sample]));put("estimateLoss",fmt(pred[sample]));
    put("lossDelta",fmt(Math.abs(pred[sample]-obs[sample])));
    put("stepLabel",(sample+1)+" / 24");
    const root=byId("chart");root.replaceChildren();
    const svg=vector(root,"svg",{viewBox:"0 0 550 240",role:"img","aria-label":"Actual and predicted loss over 24 training checkpoints. Use the slider to inspect values."});
    const min=Math.min(1,Math.floor(Math.min(...obs,...pred)));
    const max=Math.ceil(Math.max(...obs,...pred));
    const x=i=>36+i*495/23, y=v=>210-189*(v-min)/(max-min);
    for(let i=min;i<=max;i+=1){
      vector(svg,"line",{x1:35,x2:532,y1:y(i),y2:y(i),stroke:"#d7dfdc","stroke-width":1});
      vector(svg,"text",{x:23,y:y(i)+5,"text-anchor":"end",fill:"#4a6264","font-size":15},i);
    }
    vector(svg,"line",{x1:x(sample),x2:x(sample),y1:12,y2:216,stroke:"#728c90","stroke-width":1.5,"stroke-dasharray":"4 4"});
    for(const [values,color] of [[obs,"#046854"],[pred,"#b04726"]]){
      vector(svg,"polyline",{points:values.map((v,i)=>x(i)+","+y(v)).join(" "),fill:"none",stroke:color,"stroke-width":2.4,"stroke-linejoin":"round"});
      values.forEach((v,i)=>vector(svg,"circle",{cx:x(i),cy:y(v),r:i===sample?6:2.7,fill:color,stroke:i===sample?"#fff":color,"stroke-width":i===sample?2:0}));
    }
    for (const i of [0,7,12,17,23]) vector(svg,"text",{x:x(i),y:235,"text-anchor":i===23?"end":"middle",fill:"#4a6264","font-size":14},num(DATA.steps[i]));
    svg.addEventListener("click",event=>{
      const box=svg.getBoundingClientRect();
      const i=Math.round(((event.clientX-box.left)*550/box.width-36)*23/495);
      byId("step").value=Math.min(23,Math.max(0,i));forecast();
    });
    put("lossComparison","Mean absolute error for this size is "+fmt(mean(pred.map((v,i)=>Math.abs(v-obs[i]))))+
      " bits/byte. Across the 96 related releases it is "+fmt(mean(series.map((v,i)=>Math.abs(v-DATA.actual[i]))))+" bits/byte.");
  }
  ["step","size","rows","estimator"].forEach(id=>on(id,forecast));
  forecast();

  let bits=8;
  const models=Object.keys(DATA.models).reverse();
  addChoice("model",models);
  function preview() {
    const m=DATA.models[byId("model").value];
    const current=m.variants["progressive-"+bits];
    put("agreement",pct(current.agreement));
    put("decisionTotal",num(current.matches)+" / "+num(current.total)+" decisions");
    put("received",mb(current.bytes));
    put("stream",mb(m.stream_bytes));
    put("pctRaw",pct(current.pct_source));put("pctWire",pct(current.pct_stream));
    all("#levels button").forEach(b=>pressed(b,Number(b.dataset.level)===bits));
    const bars=byId("bars");bars.replaceChildren();
    function bar(title,value,secondary){
      const group=document.createElement("div");
      const line=document.createElement("div");line.className="pair";
      [title,pct(value)].forEach(txt=>{const s=document.createElement("span");s.textContent=txt;line.append(s)});
      const track=document.createElement("div");track.className="track";
      const fill=document.createElement("div");fill.className="fill"+(secondary?" other":"");
      fill.style.width=pct(value);track.append(fill);
      group.append(line,track);bars.append(group);
    }
    bar(bits===16?"Exact restoration":"Progressive "+bits+"-bit",current.agreement,false);
    if(bits!==16) bar("Uniform "+bits+"-bit control",m.variants["uniform-"+bits].agreement,true);
    if(bits===8)bar("High byte only",m.variants["high-8"].agreement,true);
    const extra=current.routes!==undefined ?
      "The same stage matched "+current.routes+" of 192 routing decisions and "+current.whole_generated+" of 192 complete generated sequences." :
      "The model chose the actual next token "+pct(current.true_next_pct)+" of the time on this text. The chart measures agreement with the full model.";
    put("previewExtra",extra);
  }
  on("model",preview);
  all("#levels button").forEach(b=>b.addEventListener("click",()=>{bits=Number(b.dataset.level);preview()}));
  preview();
  function timing(){
    const speed=Number(byId("rate").value);
    const values=DATA.rates.filter(t=>t.rate===50 && t.bits===8).map(t=>t.seconds).sort((a,b)=>a-b);
    const seconds=values[Math.floor(values.length/2)];
    const m=DATA.models["SmolLM2-135M"];
    const window=(m.stream_bytes-m.variants["progressive-8"].bytes)*8/(speed*1e6);
    const ahead=window-seconds;
    put("rateLabel",speed+" Mbit/s");
    put("timeSummary","The suffix takes "+window.toFixed(2)+" s. Processing took "+seconds.toFixed(2)+" s at the median of "+values.length+" paced trials. The estimated result is "+Math.abs(ahead).toFixed(2)+" s "+(ahead>=0?"early.":"late."));
  }
  on("rate",timing); timing();
})();
