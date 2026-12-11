import {installExportClock} from './export-clock.js';
// Shared clock for both engines. Slide source remains editable HTML.
export function mountTimeline({ deck, engine, go, current, subscribe }) {
  if (document.querySelector('.av-toolbar')) return;
  const starts=[];let total=0;
  for(const s of deck.slides){starts.push(total);total+=s.duration;}
  const params=new URLSearchParams(location.search);
  const exporting=params.get('export')==='1';
  let talkMode=deck.presentationMode==='talk'&&params.get('mode')!=='timed';
  document.documentElement.dataset.look=deck.presentationMode==='talk'?'paper':params.get('look')||(engine==='Slidev'?'charcoal':'paper');
  document.documentElement.dataset.brand=params.get('brand')==='named'?'named':'anonymous';
  document.documentElement.dataset.namedTheme=deck.namedTheme||'neutral';
  let index=Math.max(0,Math.min(deck.slides.length-1,(current?.()||0)));
  let elapsed=starts[index],playing=false,last=performance.now(),seeking=true,counting=false;
  let mediaEpoch=0;
  const pendingPlays=new WeakMap();
  const clampTime=t=>Number.isFinite(t)?Math.max(0,Math.min(total,t)):0;
  const indexAt=t=>Math.max(0,t>=total?deck.slides.length-1:starts.findLastIndex(s=>s<=t));
  const bar=document.createElement('div');bar.className='av-toolbar';
  bar.innerHTML=`<button data-action="mode" title="Talk mode stops at each slide end; timed mode advances automatically">${talkMode?'Talk mode':'Timed mode'}</button><button data-action="prev" aria-label="Previous slide">←</button><button data-action="play" class="primary">Play ${fmt(total)}</button><button data-action="next" aria-label="Next slide">→</button><select aria-label="Jump to slide" class="slide-select">${deck.slides.map((s,i)=>`<option value="${i}">${i+1}. ${s.title}</option>`).join('')}</select><input type="range" aria-label="Timeline" min="0" max="${total}" step="0.1" value="${elapsed}"><output></output><select aria-label="Appearance"><option value="charcoal">Charcoal</option><option value="paper">White</option></select><select aria-label="Branding"><option value="anonymous">Anonymous</option><option value="named">Named</option></select><button data-action="record" title="Fullscreen, 3-second countdown, then the timed deck. C shows controls.">Record mode</button>`;
  document.body.append(bar);
  const count=document.createElement('div');count.className='av-countdown';document.body.append(count);
  const notice=document.createElement('div');notice.className='av-notice';document.body.append(notice);
  const $=s=>bar.querySelector(s);
  $('.slide-select').style.maxWidth='210px';
  $('[aria-label="Appearance"]').value=document.documentElement.dataset.look;
  if(deck.presentationMode==='talk')$('[aria-label="Appearance"]').hidden=true;
  $('[aria-label="Branding"]').value=document.documentElement.dataset.brand;
  if(!deck.brandingEnabled&&!deck.authors?.length&&!deck.logos?.length)$('[aria-label="Branding"]').hidden=true;
  function inform(text){notice.textContent=text;notice.classList.add('visible');setTimeout(()=>notice.classList.remove('visible'),5000);}
  function fmt(n){return `${Math.floor(n/60)}:${String(Math.floor(n%60)).padStart(2,'0')}`;}
  function stage(){return document.querySelector(`.av-stage[data-slide-id="${deck.slides[index].id}"]`);}
  function capture(on){document.body.classList.toggle('av-capture',on);}
  function pause(reason='user'){playing=false;mediaEpoch++;document.body.dataset.pauseReason=reason;document.querySelectorAll('.av-stage video').forEach(v=>v.pause());render(true);}
  function seek(t,run=false){
    elapsed=clampTime(Number(t));playing=run;mediaEpoch++;last=performance.now();seeking=true;
    const next=indexAt(elapsed);
    if(next!==index){index=next;go(index);}
    render(true);
  }
  function move(i){seek(starts[Math.max(0,Math.min(deck.slides.length-1,i))]);}
  function toggle(){if(counting)return;if(playing)pause();else{if(talkMode&&elapsed>=starts[index]+deck.slides[index].duration-.02)seek(starts[index]);else if(elapsed>=total)seek(0);playing=true;mediaEpoch++;last=performance.now();render(true);}}
  function playVideo(v){
    if(pendingPlays.has(v))return;
    const attempt={epoch:mediaEpoch};
    pendingPlays.set(v,attempt);
    v.play().catch(error=>{
      // pause(), seeking, or a slide change can legitimately cancel play().
      // A rejected request from that earlier state must not stop a new one.
      if(error.name==='AbortError'||attempt.epoch!==mediaEpoch||!playing||!stage().contains(v))return;
      v.dataset.playError=error.name;
      console.error('Slide video could not play:',v.dataset.clip,error);
      inform(error.name==='NotAllowedError'?'Click Play to allow video playback.':'A video could not play. Reload the presentation and try again.');
      pause('media-error');
    }).finally(()=>{if(pendingPlays.get(v)===attempt)pendingPlays.delete(v);});
  }
  function mediaUpdate(v,local,force){
    if(exporting)return;
    const at=Number(v.dataset.at||0),until=Number(v.dataset.until||Infinity);
    const visible=local>=at&&local<until;
    if(!visible){v.pause();return;}
    v.preload='auto';
    const rate=Number(v.dataset.rate||1),start=Number(v.dataset.start||0);
    const end=Math.min(Number(v.dataset.end||Infinity),Number.isFinite(v.duration)?Math.max(0,v.duration-.055):Infinity);
    const target=Math.min(end,start+Math.max(0,local-at)*rate);
    if(v.readyState>=1&&(force||Math.abs(v.currentTime-target)>.65)){
      try{v.currentTime=target;}catch{/* metadata is still loading */}
    }
    if(v.playbackRate!==rate)v.playbackRate=rate;
    if(playing&&target<end-.02){if(v.paused)playVideo(v);}
    else if(!v.paused)v.pause();
  }
  function render(force=false){
    const el=stage();const local=elapsed-starts[index];
    document.body.dataset.timelineState=playing?'playing':elapsed>=total?'ended':'paused';
    document.body.dataset.elapsed=elapsed.toFixed(3);document.body.dataset.activeSlide=deck.slides[index].id;
    document.querySelectorAll('.av-stage').forEach(s=>{if(s!==el)s.querySelectorAll('video').forEach(v=>{if(!v.paused)v.pause();});});
    if(el){
      el.dataset.localTime=local.toFixed(3);
      el.querySelectorAll('[data-at]').forEach(n=>n.classList.toggle('cue-hidden',local<Number(n.dataset.at)||local>=Number(n.dataset.until||Infinity)));
      el.querySelectorAll('[data-focus-at]').forEach(n=>n.classList.toggle('is-muted',local<Number(n.dataset.focusAt)||local>=Number(n.dataset.focusUntil)));
      el.querySelectorAll('[data-focus-all-at]').forEach(n=>n.classList.toggle('show-all',local>=Number(n.dataset.focusAllAt)));
      el.querySelectorAll('video').forEach(v=>mediaUpdate(v,local,force));
    }
    $('[data-action="play"]').textContent=playing?'Pause':talkMode?'Play slide':elapsed>=total?`Replay ${fmt(total)}`:elapsed>0?'Resume':`Play ${fmt(total)}`;
    $('output').textContent=`${fmt(elapsed)} / ${fmt(total)}`;
    $('.slide-select').value=String(index);$('[aria-label="Timeline"]').value=String(elapsed);
  }
  function tick(){
    // RAF's timestamp belongs to the start of its frame. A Play/seek handler
    // may run later in that same frame, so subtracting its performance.now()
    // from the RAF timestamp can produce a negative elapsed time and index -1.
    // Sample the same monotonic clock here as in every input handler.
    const now=performance.now();
    if(playing){
      elapsed=clampTime(elapsed+Math.max(0,now-last)/1000);
      const slideEnd=starts[index]+deck.slides[index].duration;
      if(talkMode&&elapsed>=slideEnd){elapsed=slideEnd-.001;playing=false;mediaEpoch++;}
      const next=indexAt(elapsed);
      if(next!==index){index=next;mediaEpoch++;go(index);seeking=true;}
      if(elapsed>=total)playing=false;
    }
    last=now;render(seeking);seeking=false;requestAnimationFrame(tick);
  }
  async function record(){
    if(counting)return;pause();seek(0);talkMode=false;$('[data-action="mode"]').textContent='Timed mode';counting=true;
    try{await document.documentElement.requestFullscreen();}catch{inform('Use your browser’s fullscreen mode for a clean 16:9 recording.');}
    count.textContent='Loading media';count.classList.add('visible');
    const videos=[...document.querySelectorAll('.av-stage video')];
    await Promise.all(videos.map(v=>new Promise(resolve=>{
      v.preload='auto';if(v.readyState>=3)return resolve();
      const done=()=>{v.removeEventListener('canplay',done);resolve();};
      v.addEventListener('canplay',done,{once:true});setTimeout(done,8000);v.load();
    })));
    if(!counting){count.classList.remove('visible');return;}
    capture(true);
    for(let n=3;n>0;n--){if(!counting)break;count.textContent=String(n);await new Promise(r=>setTimeout(r,1000));}
    count.classList.remove('visible');if(counting){counting=false;seek(0,true);}
  }
  bar.addEventListener('click',e=>{const a=e.target.dataset.action;if(a==='mode'){talkMode=!talkMode;e.target.textContent=talkMode?'Talk mode':'Timed mode';pause('mode-change');}if(a==='play')toggle();if(a==='prev')move(index-1);if(a==='next')move(index+1);if(a==='record')record();});
  $('.slide-select').addEventListener('change',e=>move(Number(e.target.value)));
  $('[aria-label="Timeline"]').addEventListener('input',e=>seek(e.target.value));
  $('[aria-label="Appearance"]').addEventListener('change',e=>document.documentElement.dataset.look=e.target.value);
  $('[aria-label="Branding"]').addEventListener('change',e=>{document.documentElement.dataset.brand=e.target.value;const url=new URL(location.href);url.searchParams.set('brand',e.target.value);history.replaceState(null,'',url);render();});
  document.addEventListener('keydown',e=>{
    if(/INPUT|SELECT|TEXTAREA/.test(e.target.tagName))return;
    if(['Space','ArrowRight','ArrowLeft','Home','KeyR','KeyC','KeyF','Escape'].includes(e.code)){e.preventDefault();e.stopImmediatePropagation();}
    if(e.code==='Space')toggle();
    if(e.code==='ArrowRight')move(index+1);
    if(e.code==='ArrowLeft')move(index-1);
    if(e.code==='Home'||e.code==='KeyR'){counting=false;count.classList.remove('visible');seek(0);}
    if(e.code==='KeyC')capture(!document.body.classList.contains('av-capture'));
    if(e.code==='KeyF'){if(document.fullscreenElement)document.exitFullscreen();else document.documentElement.requestFullscreen().catch(()=>{});}
    if(e.code==='Escape'){counting=false;count.classList.remove('visible');capture(false);pause('escape');}
  },true);
  document.addEventListener('visibilitychange',()=>{if(document.hidden&&playing){pause('background');inform('Playback paused while the presentation was in the background.');}});
  document.addEventListener('fullscreenchange',()=>{if(!document.fullscreenElement){capture(false);if(playing)pause('fullscreen-exit');}});
  subscribe?.(i=>{if(i!==index&&Number.isInteger(i)&&i>=0&&i<deck.slides.length){index=i;elapsed=starts[i];playing=false;mediaEpoch++;seeking=true;render(true);}});
  if(exporting){installExportClock({deck,starts,total,seek,stage});render(true);return {pause};}
  if(params.has('time'))seek(Number(params.get('time')));
  else render(true);
  requestAnimationFrame(tick);
  return {pause};
}
