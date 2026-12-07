(function(){
const $=s=>document.querySelector(s), $$=s=>Array.from(document.querySelectorAll(s));
const COLORS=['#f2c14e','#9acdb8','#d29aba','#c5afe5','#8fb4f6','#ef933f'];
const SVGNS='http://www.w3.org/2000/svg';
function el(tag,attrs,parent){const e=document.createElementNS(SVGNS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);if(parent)parent.appendChild(e);return e;}


/* ---------- 1 loop ---------- */
const start=['Once',' upon',' a',' time'];
const cont=[',',' a',' robot',' learned',' to',' bake',' bread','.',' Every',' morning',' it'];
let loopN=0,loopTimer=null;
function renderLoop(newIdx){
  const t=$('#loopText');t.innerHTML='';
  start.concat(cont.slice(0,loopN)).forEach((w,i)=>{const s=document.createElement('span');s.className='tk'+(i===newIdx?' new':'');s.textContent=w.replace(/^ /,' ');t.appendChild(s);});
}
function loopStep(){
  if(loopN>=cont.length){stopLoop();return;}
  const m=$('#loopModel');m.classList.remove('busy');void m.offsetWidth;m.classList.add('busy');
  $('#loopNext').textContent='"'+cont[loopN]+'"';
  loopN++;renderLoop(start.length+loopN-1);
  if(loopN>=cont.length){stopLoop();$('#loopStep').disabled=true;}
}
function stopLoop(){clearInterval(loopTimer);loopTimer=null;$('#loopPlay').textContent='Auto-play';}
$('#loopStep').onclick=loopStep;
$('#loopPlay').onclick=()=>{if(loopTimer){stopLoop();return;}if(loopN>=cont.length)reset1();$('#loopPlay').textContent='Pause';loopStep();loopTimer=setInterval(loopStep,750);};
function reset1(){stopLoop();loopN=0;$('#loopNext').textContent='?';$('#loopStep').disabled=false;renderLoop(-1);}
$('#loopReset').onclick=reset1;renderLoop(-1);

/* ---------- 2 tokens ---------- */
const SUF=['ization','ations','ation','izers','izer','ably','ness','ment','ing','ers','est','ed','ly','er','s'];
const PRE=['un','re','pre','over'];
function splitWord(w){ // w may start with a space
  const sp=w[0]===' '?' ':'';let core=sp?w.slice(1):w;
  if(core.length<=5||!/^[A-Za-z]+$/.test(core))return [w];
  const out=[];let pre='';
  for(const p of PRE){if(core.toLowerCase().startsWith(p)&&core.length-p.length>4){pre=core.slice(0,p.length);core=core.slice(p.length);break;}}
  let suf='';
  for(const s of SUF){if(core.toLowerCase().endsWith(s)&&core.length-s.length>=3){suf=core.slice(core.length-s.length);core=core.slice(0,core.length-s.length);break;}}
  const pieces=[];if(pre)pieces.push(pre);
  if(core.length>7){pieces.push(core.slice(0,Math.ceil(core.length/2)));pieces.push(core.slice(Math.ceil(core.length/2)));}else pieces.push(core);
  if(suf)pieces.push(suf);
  pieces[0]=sp+pieces[0];return pieces;
}
function hashId(s){let h=2166136261;for(let i=0;i<s.length;i++){h^=s.charCodeAt(i);h=Math.imul(h,16777619);}return (h>>>0)%151000+100;}
function tokenize(){
  const txt=$('#tokIn').value;const raw=txt.match(/ ?[A-Za-z]+| ?\d| ?[^\sA-Za-z\d]|\s+/g)||[];
  let toks=[];raw.forEach(r=>{toks=toks.concat(splitWord(r));});
  const out=$('#tokOut');out.innerHTML='';
  toks.forEach((t,i)=>{const d=document.createElement('span');d.className='tok';
    const b=document.createElement('b');b.textContent=t.replace(/ /g,'␣');b.style.background=COLORS[i%6];
    const id=document.createElement('i');id.textContent=hashId(t);d.appendChild(b);d.appendChild(id);out.appendChild(d);});
  $('#tokChars').textContent=txt.length;$('#tokCount').textContent=toks.length;
}
$('#tokIn').addEventListener('input',tokenize);tokenize();

/* ---------- 3 embeddings ---------- */
const emb=[
 ['cat',95,70,'#d29aba'],['dog',130,95,'#d29aba'],['puppy',150,60,'#d29aba'],['kitten',80,110,'#d29aba'],
 ['apple',430,80,'#f2c14e'],['banana',480,115,'#f2c14e'],['bread',420,135,'#f2c14e'],['soup',500,65,'#f2c14e'],
 ['king',110,250,'#c5afe5'],['queen',165,280,'#c5afe5'],['prince',90,295,'#c5afe5'],['castle',190,235,'#c5afe5'],
 ['seven',430,250,'#8fb4f6'],['three',480,280,'#8fb4f6'],['ten',520,235,'#8fb4f6'],['42',455,300,'#8fb4f6'],
 ['run',300,170,'#9acdb8'],['jump',330,200,'#9acdb8']];
const es=$('#embSvg');
el('line',{x1:300,y1:15,x2:300,y2:325,stroke:'#352b40'},es);el('line',{x1:15,y1:170,x2:585,y2:170,stroke:'#352b40'},es);
[['animals',115,30,'#d29aba'],['food',465,30,'#f2c14e'],['royalty',140,330,'#c5afe5'],['numbers',475,333,'#8fb4f6']].forEach(([t,x,y,c])=>{const tx=el('text',{x,y,'text-anchor':'middle','font-size':13,'font-weight':700,opacity:.75},es);tx.style.fill=c;tx.textContent=t;});
emb.forEach(([w,x,y,c])=>{
  const g=el('g',{class:'pt',tabindex:0},es);
  el('circle',{cx:x,cy:y,r:6,fill:c},g);
  const t=el('text',{x:x+10,y:y+4,'font-size':14},g);t.textContent=w;
  const show=()=>{$$('.pt').forEach(p=>p.classList.remove('on'));g.classList.add('on');
    const vx=((x-300)/300).toFixed(2),vy=((170-y)/170).toFixed(2);
    const near=emb.filter(e=>e[0]!==w).map(e=>[e[0],Math.hypot(e[1]-x,e[2]-y)]).sort((a,b)=>a[1]-b[1]).slice(0,2).map(e=>e[0]);
    $('#embInfo').innerHTML='<b style="color:'+c+'">'+w+'</b> → <span class="mono">['+vx+', '+vy+']</span> &nbsp;·&nbsp; nearest: '+near.join(', ');};
  g.addEventListener('mouseenter',show);g.addEventListener('click',show);g.addEventListener('focus',show);
});

/* ---------- 4 layers ---------- */
const models=[{n:'Qwen3-0.6B',L:28,d:'1,024'},{n:'Qwen3-32B',L:64,d:'5,120'}];
let mIdx=0,layTimer=null;
const vec=Array.from({length:32},()=>Math.random()*2-1);
function drawVec(){const vb=$('#vecbar');vb.innerHTML='';vec.forEach(v=>{const s=document.createElement('span');const a=Math.min(1,Math.abs(v));s.style.background=v>0?`rgba(154,205,184,${.15+a*.85})`:`rgba(197,175,229,${.15+a*.85})`;vb.appendChild(s);});}
function buildStack(){
  clearInterval(layTimer);layTimer=null;$('#layRun').disabled=false;
  const st=$('#stack');st.innerHTML='';const m=models[mIdx];
  const h=m.L>40?5:9;
  for(let i=0;i<m.L;i++){const d=document.createElement('div');d.className='L';d.style.height=h+'px';st.appendChild(d);}
  $('#stackLbl').innerHTML=`<b style="color:var(--text);font-weight:550">${m.n}</b>: ${m.L} layers, ${m.d} numbers per vector`;
  $('#layNow').textContent='';$$('.flow .f').forEach(f=>f.classList.remove('on'));drawVec();
}
$$('[data-m]').forEach(b=>b.onclick=()=>{$$('[data-m]').forEach(x=>x.classList.remove('sel'));b.classList.add('sel');mIdx=+b.dataset.m;buildStack();});
$('#layRun').onclick=()=>{
  buildStack();$('#layRun').disabled=true;
  const Ls=$$('#stack .L');const steps=['fIn','fAtt','fAdd1','fMlp','fAdd2'];let li=0,si=0;
  const fast=Ls.length>40;
  layTimer=setInterval(()=>{
    if(li>=Ls.length){clearInterval(layTimer);layTimer=null;$('#layRun').disabled=false;$$('.flow .f').forEach(f=>f.classList.remove('on'));$('#layNow').textContent='done → on to the output';return;}
    Ls.forEach((L,i)=>{L.classList.toggle('lit',i===li);L.classList.toggle('past',i<li);});
    $('#layNow').textContent='(layer '+(li+1)+' of '+Ls.length+')';
    $$('.flow .f').forEach(f=>f.classList.remove('on'));$('#'+steps[si]).classList.add('on');
    if(si===2||si===4){for(let k=0;k<vec.length;k++){vec[k]=Math.max(-1,Math.min(1,vec[k]+(Math.random()-.5)*.35));}drawVec();}
    si++;if(si>=steps.length||(fast&&si>=1)){ if(fast){for(let k=0;k<vec.length;k++)vec[k]=Math.max(-1,Math.min(1,vec[k]+(Math.random()-.5)*.25));drawVec();$$('.flow .f').forEach((f,i)=>f.classList.toggle('on',i===(li%4)+1));} si=0;li++;}
  },fast?110:140);
};
buildStack();

/* ---------- 5 attention ---------- */
const words=['The','dog','chased','the','ball','because','it','was','excited'];
// illustrative weights: W[head][query] = {key:weight}
const W=[
 {0:{0:1},1:{0:.3,1:.7},2:{1:.6,2:.3,0:.1},3:{3:.6,2:.4},4:{2:.5,3:.2,4:.3},5:{2:.4,4:.3,5:.3},6:{1:.62,4:.22,3:.06,6:.1},7:{6:.6,1:.3,7:.1},8:{1:.55,6:.3,8:.15}},
 {0:{0:1},1:{0:.85,1:.15},2:{1:.85,2:.15},3:{2:.85,3:.15},4:{3:.85,4:.15},5:{4:.85,5:.15},6:{5:.85,6:.15},7:{6:.85,7:.15},8:{7:.85,8:.15}}
];
let head=0,qSel=6;
const aw=$('#attWords');
words.forEach((w,i)=>{const b=document.createElement('button');b.textContent=w;b.onclick=()=>{qSel=i;drawAtt();};aw.appendChild(b);});
$$('[data-h]').forEach(b=>b.onclick=()=>{$$('[data-h]').forEach(x=>x.classList.remove('sel'));b.classList.add('sel');head=+b.dataset.h;drawAtt();});
function drawAtt(){
  const btns=$$('#attWords button');
  btns.forEach((b,i)=>{b.classList.toggle('q',i===qSel);b.classList.toggle('future',i>qSel);});
  const svg=$('#attSvg');svg.innerHTML='';
  const wrap=$('#attInner').getBoundingClientRect();
  svg.setAttribute('viewBox',`0 0 ${wrap.width} ${wrap.height}`);
  const centers=btns.map(b=>{const r=b.getBoundingClientRect();return {x:r.left-wrap.left+r.width/2,y:r.bottom-wrap.top};});
  const maxY=wrap.height-6;
  const qc=centers[qSel];const ws=W[head][qSel];
  const list=[];
  Object.keys(ws).forEach(k=>{k=+k;const wt=ws[k];const kc=centers[k];
    const c=k===qSel?'#f2c14e':['#9acdb8','#d29aba','#c5afe5','#8fb4f6'][k%4];
    if(k===qSel){el('circle',{cx:qc.x,cy:qc.y+10,r:5+wt*6,fill:'none',stroke:c,'stroke-width':1+wt*5,opacity:.45+wt*.55},svg);}
    else{const low=Math.max(qc.y,kc.y);const d=Math.min(maxY,low+22+Math.abs(qc.x-kc.x)*.18);
      el('path',{d:`M${qc.x},${qc.y+2} C${qc.x},${d} ${kc.x},${d} ${kc.x},${kc.y+2}`,fill:'none',stroke:c,'stroke-width':1.5+wt*8,opacity:.35+wt*.65,'stroke-linecap':'round'},svg);
      el('circle',{cx:kc.x,cy:kc.y+3,r:3,fill:c},svg);}
    list.push([words[k]+(k===qSel?' (itself)':''),wt]);});
  const box=$('#attWrap');if(box.scrollWidth>box.clientWidth){const xs=Object.keys(ws).map(k=>centers[+k].x);const qr=btns[qSel].offsetLeft+btns[qSel].offsetWidth;box.scrollLeft=Math.max(0,Math.min(Math.min(...xs)-30,qr-box.clientWidth+8));}
  list.sort((a,b)=>b[1]-a[1]);
  $('#attList').innerHTML='<b style="color:var(--gold);font-weight:550">'+words[qSel]+'</b> looks at: '+list.map(([w,v])=>w+' <span class="mono">'+Math.round(v*100)+'%</span>').join(' · ');
}
window.addEventListener('resize',drawAtt);drawAtt();

/* ---------- 6 matmul ---------- */
const N=6;let Wm=[],Xv=[],mmRowI=0,mmTimer=null;
function cval(v,max){const t=(v+max)/(2*max);return t<.5?`rgba(197,175,229,${.25+(.5-t)*1.5})`:`rgba(154,205,184,${.25+(t-.5)*1.5})`;}
function mmInit(){
  clearInterval(mmTimer);mmTimer=null;mmRowI=0;
  Wm=Array.from({length:N},()=>Array.from({length:N},()=>Math.floor(Math.random()*7)-3));
  Xv=Array.from({length:N},()=>Math.floor(Math.random()*5)-2);
  const w=$('#mmW');w.style.gridTemplateColumns=`repeat(${N},22px)`;w.innerHTML='';
  Wm.forEach(r=>r.forEach(v=>{const s=document.createElement('span');s.textContent=v;s.style.background=cval(v,3);s.style.color=Math.abs(v)>=2?'#13131c':'#f0ecf5';w.appendChild(s);}));
  const x=$('#mmX');x.innerHTML='';Xv.forEach(v=>{const s=document.createElement('span');s.textContent=v;s.style.background=cval(v,2);s.style.color=Math.abs(v)>=2?'#13131c':'#f0ecf5';x.appendChild(s);});
  const y=$('#mmY');y.innerHTML='';for(let i=0;i<N;i++){const s=document.createElement('span');s.style.width='40px';s.style.background='#231c2c';s.style.color='#f0ecf5';s.textContent='·';y.appendChild(s);}
  $('#mmCalc').textContent='Each result = one row of the grid, multiplied number-by-number with the vector, then added up.';
  $('#mmStep').disabled=false;
}
function mmStep(){
  if(mmRowI>=N)return;
  const ws=$$('#mmW span'),xs=$$('#mmX span'),ys=$$('#mmY span');
  ws.forEach(s=>s.classList.remove('hl'));xs.forEach(s=>s.classList.add('hl'));ys.forEach(s=>s.classList.remove('hl'));
  const r=mmRowI;let sum=0;const parts=[];
  for(let j=0;j<N;j++){ws[r*N+j].classList.add('hl');sum+=Wm[r][j]*Xv[j];parts.push(`(${Wm[r][j]}×${Xv[j]})`);}
  ys[r].textContent=sum;ys[r].style.background=cval(Math.max(-12,Math.min(12,sum)),12);ys[r].style.color=Math.abs(sum)>=6?'#13131c':'#f0ecf5';ys[r].classList.add('hl');
  $('#mmCalc').textContent=`row ${r+1}: ${parts.join(' + ')} = ${sum}`;
  mmRowI++;if(mmRowI>=N){$('#mmStep').disabled=true;}
}
$('#mmStep').onclick=mmStep;
$('#mmAll').onclick=()=>{if(mmRowI>=N)mmInit();clearInterval(mmTimer);mmStep();mmTimer=setInterval(()=>{if(mmRowI>=N){clearInterval(mmTimer);mmTimer=null;return;}mmStep();},450);};
$('#mmReset').onclick=mmInit;mmInit();

/* ---------- 7 output ---------- */
const cands=[[' eggs',5.1],[' oatmeal',4.3],[' toast',4.0],[' pancakes',3.7],[' fruit',3.3],[' pizza',1.8],[' nothing',1.2]];
let lastPick=-1;
function probs(T){
  if(T<=0.001){const p=cands.map(()=>0);p[0]=1;return p;}
  const ex=cands.map(c=>Math.exp(c[1]/T));const s=ex.reduce((a,b)=>a+b,0);return ex.map(e=>e/s);
}
function drawBars(){
  const T=+$('#temp').value;$('#tempV').textContent=T.toFixed(2);
  const p=probs(T);const bx=$('#bars');
  if(!bx.children.length){cands.forEach(c=>{const r=document.createElement('div');r.className='bar';r.innerHTML=`<div class="t">${c[0].trim()}</div><div class="tr"><div class="fill"></div></div><div class="pc"></div>`;bx.appendChild(r);});}
  Array.from(bx.children).forEach((r,i)=>{r.querySelector('.fill').style.width=(p[i]*100)+'%';r.querySelector('.pc').textContent=(p[i]*100).toFixed(p[i]<.1?1:0)+'%';r.classList.toggle('picked',i===lastPick);});
}
$('#temp').addEventListener('input',()=>{lastPick=-1;drawBars();});
$('#sampleBtn').onclick=()=>{
  const p=probs(+$('#temp').value);let r=Math.random(),i=0;for(;i<p.length-1;i++){r-=p[i];if(r<=0)break;}
  lastPick=i;drawBars();
  $('#sampled').innerHTML='"The best thing to eat for breakfast is<span style="color:var(--gold);font-weight:550">'+cands[i][0]+'</span>" <span style="font-size:13.5px;color:var(--quiet)">→ append, then guess again</span>';
};
drawBars();

/* ---------- 8 prefill / decode ---------- */
const prompt=['What','is','the','capital','of','France','?'];
const gen=[' The',' capital',' is',' Paris','.'];
let pdTimers=[];
function pdReset(){pdTimers.forEach(clearTimeout);pdTimers=[];$('#pdLane').innerHTML='';$('#kv').innerHTML='';$('#pdMeter').style.width='0';$('#pdMeter').style.transition='none';$('#pdSweeps').textContent='Sweeps: 0';$('#pdPhase').textContent='Press the button to read a short prompt, then write an answer.';$('#pdRun').disabled=false;}
function chip(t,cls){const c=document.createElement('span');c.className='chip '+cls+' go';c.textContent=t;$('#pdLane').appendChild(c);}
function kvAdd(t,col){const k=document.createElement('div');k.className='kvc';k.style.background=col;k.textContent=t.trim().slice(0,4);k.title='keys + values for "'+t.trim()+'"';$('#kv').appendChild(k);}
function sweep(ms){const m=$('#pdMeter');m.style.transition='none';m.style.width='0';void m.offsetWidth;m.style.transition=`width ${ms}ms linear`;m.style.width='100%';}
let sweeps=0;
$('#pdRun').onclick=()=>{
  pdReset();$('#pdRun').disabled=true;sweeps=0;
  const at=(ms,f)=>pdTimers.push(setTimeout(f,ms));
  $('#pdPhase').innerHTML='<span style="color:var(--blue)">Prefill:</span> all prompt tokens go through together (compute-bound)';
  at(100,()=>{prompt.forEach(t=>chip(t,'p'));sweep(900);sweeps=1;$('#pdSweeps').textContent='Sweeps: 1 (for '+prompt.length+' tokens)';});
  at(1000,()=>prompt.forEach(t=>kvAdd(t,'#8fb4f6')));
  let t0=1500;
  gen.forEach((g,i)=>{
    at(t0+i*1100,()=>{$('#pdPhase').innerHTML='<span style="color:var(--jade)">Decode:</span> one token at a time; every token needs a full read of the weights (memory-bandwidth-bound)';sweep(900);});
    at(t0+i*1100+900,()=>{chip(g,'g');kvAdd(g,'#9acdb8');sweeps++;$('#pdSweeps').textContent='Sweeps: '+sweeps+' (1 for the prompt + '+(sweeps-1)+' for written tokens)';});
  });
  at(t0+gen.length*1100+200,()=>{$('#pdPhase').innerHTML='Done. The KV cache now holds '+(prompt.length+gen.length)+' tokens, so nothing earlier is recomputed.';$('#pdRun').disabled=false;});
};
$('#pdReset').onclick=pdReset;

/* ---------- 9 quant ---------- */
const bitOpts=[16,8,4,2];
const qs=$('#qSvg');
const vals=Array.from({length:60},(_,i)=>Math.sin(i*.31)*.7+Math.sin(i*.83+1)*.25);
function drawQ(){
  const b=bitOpts[+$('#bits').value];$('#bitsV').textContent=b+'-bit';
  qs.innerHTML='';
  const levels=Math.pow(2,b);const showLv=b<=4?levels:0;
  const y=v=>100-v*90;
  if(showLv){for(let k=0;k<levels;k++){const v=-1+2*k/(levels-1);el('line',{x1:10,x2:590,y1:y(v),y2:y(v),stroke:'#352b40','stroke-dasharray':'3 4'},qs);}}
  const q=v=>{if(b>=16)return v;const st=2/(levels-1);return Math.round((v+1)/st)*st-1;};
  let err=0;
  vals.forEach((v,i)=>{const x=15+i*9.6;const qv=q(v);err+=Math.abs(qv-v);
    el('line',{x1:x,x2:x,y1:y(v),y2:y(qv),stroke:'#d29aba','stroke-width':1.5,opacity:.8},qs);
    el('circle',{cx:x,cy:y(v),r:2.6,fill:'#5d4c6c'},qs);
    el('circle',{cx:x,cy:y(qv),r:3.2,fill:'#9acdb8'},qs);});
  const lvTxt=b>=16?'65,536 allowed values: basically the original numbers':levels+' allowed values'+(b===8?'':' — visible rounding');
  $('#qDesc').innerHTML='<b style="color:var(--text);font-weight:550">'+b+' bits</b> → '+lvTxt+'. Average rounding error in this toy: <span class="mono">'+(err/vals.length).toFixed(3)+'</span> (pink ticks).';
  const fmt=g=>g>=1?g.toFixed(g<10?1:0)+' GB':Math.round(g*1000)+' MB';
  const g1=0.6*b/8,g2=32*b/8;
  $('#sz1').textContent=fmt(g1);$('#sz2').textContent=fmt(g2);
  $('#sb1').style.width=(g1/1.2*100)+'%';$('#sb2').style.width=(g2/64*100)+'%';
}
$('#bits').addEventListener('input',drawQ);drawQ();

/* ---------- 10 cpu ---------- */
$('#cpuRun').onclick=()=>{
  const fp='3f9a 01c7 e2b4 8d55';
  ['c0','c1','c2'].forEach((id,i)=>{const e=$('#'+id);e.textContent='running…';e.style.color='var(--quiet)';
    setTimeout(()=>{e.textContent=fp;e.style.color='var(--jade)';},500+i*350);});
};
})();
