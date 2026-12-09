{
  const tray = document.getElementById('tray');
  const slides = [...tray.children];
  const dots = document.getElementById('dots');
  dots.innerHTML = slides.map((_, i) => `<button role="tab" aria-label="Case ${i + 1}"></button>`).join('');
  const dotEls = [...dots.children];
  let cur = 0, timer = null;
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const go = i => { cur = (i + slides.length) % slides.length; tray.scrollTo({ left: slides[cur].offsetLeft - tray.offsetLeft, behavior: still ? 'auto' : 'smooth' }); };
  const mark = () => dotEls.forEach((d, i) => d.setAttribute('aria-current', i === cur ? 'true' : 'false'));
  const io = new IntersectionObserver(es => { for (const e of es) if (e.isIntersecting && e.intersectionRatio > .6) { cur = slides.indexOf(e.target); mark(); } }, { root: tray, threshold: [.6] });
  slides.forEach(s => io.observe(s));
  document.querySelector('.uc #prev').onclick = () => { stop(); go(cur - 1); };
  document.querySelector('.uc #uc-next').onclick = () => { stop(); go(cur + 1); };
  dotEls.forEach((d, i) => d.onclick = () => { stop(); go(i); });
  tray.addEventListener('keydown', e => { if (e.key === 'ArrowRight') { e.preventDefault(); stop(); go(cur + 1); } if (e.key === 'ArrowLeft') { e.preventDefault(); stop(); go(cur - 1); } });
  const start = () => { if (!still && !timer) timer = setInterval(() => go(cur + 1), 7000); };
  const stop = () => { clearInterval(timer); timer = null; };
  const sec = tray.closest('section');
  sec.addEventListener('mouseenter', stop); sec.addEventListener('mouseleave', start);
  sec.addEventListener('focusin', stop);
  tray.addEventListener('touchstart', stop, { passive: true });
  mark(); start();
}
