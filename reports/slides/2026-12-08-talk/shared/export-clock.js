// Offline export contract: explicit time, deterministic opacity, decoded video frames.
// The ordinary viewer never installs this clock.
export function installExportClock({ deck, starts, total, seek, stage }) {
  const style = document.createElement('style');
  style.textContent = '*{transition:none!important;animation:none!important}';
  document.head.append(style);
  document.body.classList.add('av-capture');
  const baseOpacity = new WeakMap();
  document.querySelectorAll('[data-at]').forEach(n => {
    baseOpacity.set(n, Number(getComputedStyle(n).opacity));
  });

  // CSS ease, cubic-bezier(.25,.1,.25,1), evaluated from presentation time.
  function ease(x) {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    const cubic = (t, a, b) => 3*(1-t)*(1-t)*t*a + 3*(1-t)*t*t*b + t*t*t;
    let lo=0, hi=1;
    for (let i=0; i<18; i++) {
      const mid=(lo+hi)/2;
      if (cubic(mid,.25,.25)<x) lo=mid; else hi=mid;
    }
    return cubic((lo+hi)/2,.1,1);
  }
  async function mediaFrame(v, local) {
    const waitFor = (event, action) => new Promise((resolve, reject) => {
      const cleanup = () => {clearTimeout(timer);v.removeEventListener(event,done);v.removeEventListener('error',error);};
      const done = () => {cleanup();resolve();};
      const error = () => {cleanup();reject(new Error(`Video failed: ${v.currentSrc}`));};
      const timer=setTimeout(() => {cleanup();reject(new Error(`Video ${event} timed out: ${v.currentSrc}`));},30000);
      v.addEventListener(event,done,{once:true});v.addEventListener('error',error,{once:true});
      action?.();
    });
    v.pause();
    if (v.error) throw new Error(`Video error ${v.error.code}: ${v.currentSrc}`);
    if (v.readyState<2) await waitFor('loadeddata',()=>{v.preload='auto';v.load();});
    const at=Number(v.dataset.at||0), rate=Number(v.dataset.rate||1);
    const end=Math.min(Number(v.dataset.end||Infinity),Math.max(0,v.duration-.055));
    const target=Math.min(end,Number(v.dataset.start||0)+Math.max(0,local-at)*rate);
    if (Math.abs(v.currentTime-target)>0.000001 || v.seeking) {
      await waitFor('seeked',()=>{v.currentTime=target;});
    }
    return [v.dataset.clip||v.getAttribute('src'),target];
  }
  window.__deckExport = {
    version:1, total, slides:deck.slides.map((s,i)=>({id:s.id,start:starts[i],duration:s.duration})),
    async renderFrame(time) {
      if (!Number.isFinite(time)||time<0||time>=total) throw new Error(`Time outside deck: ${time}`);
      seek(time);
      const el=stage(), local=time-starts[deck.slides.findIndex(s=>s.id===el.dataset.slideId)];
      const state=[el.dataset.slideId];
      el.querySelectorAll('[data-at]').forEach(n=>{
        const at=Number(n.dataset.at), until=Number(n.dataset.until||Infinity);
        const visible=local>=at&&local<until;
        const opacity=(baseOpacity.get(n)??1)*(at===0||n.hasAttribute('data-instant')?1:ease((local-at)/.23));
        n.style.opacity=String(visible?opacity:0);
        state.push(visible?opacity:0);
      });
      el.querySelectorAll('[data-focus-at]').forEach(n=>{
        const at=Number(n.dataset.focusAt), until=Number(n.dataset.focusUntil);
        const all=Number(n.closest('[data-focus-all-at]')?.dataset.focusAllAt??Infinity);
        let opacity;
        if(local>=all) {
          const before=all>at&&all<=until?1:.14;
          opacity=before+(1-before)*ease((local-all)/.35);
        } else if(local>=until) opacity=1-.86*ease((local-until)/.35);
        else if(local>=at) opacity=at===0?1:.14+.86*ease((local-at)/.35);
        else opacity=.14;
        n.style.opacity=String(opacity);state.push(opacity);
      });
      const media=[...el.querySelectorAll('video')].filter(v=>local>=Number(v.dataset.at||0)&&local<Number(v.dataset.until||Infinity));
      state.push(...await Promise.all(media.map(v=>mediaFrame(v,local))));
      await Promise.all([...el.querySelectorAll('img')].map(img=>img.decode()));
      await document.fonts.ready;
      // Let decoded video reach the compositor before taking the lossless frame.
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
      return {slide:el.dataset.slideId,local,signature:JSON.stringify(state),media:media.map(v=>({clip:v.dataset.clip,time:v.currentTime,ready:v.readyState}))};
    }
  };
}
