// "On this page" sidebar on the /models/ pages: highlights the section in view.
(() => {
  const toc = document.querySelector('.toc');
  if (!toc) return;
  const links = [...toc.querySelectorAll('a[href^="#"]')];
  const heads = links.map(a => document.getElementById(decodeURIComponent(a.hash.slice(1))));
  const narrow = matchMedia('(max-width: 1179px)');
  const fit = () => narrow.matches ? toc.removeAttribute('open') : toc.setAttribute('open', '');
  fit();
  narrow.addEventListener('change', fit);
  toc.querySelector('summary').addEventListener('click', e => { if (!narrow.matches) e.preventDefault(); });

  const LINE = 120;  // a heading is current once its top passes this far from the top of the window
  let current = -1, lock = 0;
  const set = i => {
    if (i === current) return;
    current = i;
    links.forEach((a, j) => {
      a.classList.toggle('active', j === i);
      j === i ? a.setAttribute('aria-current', 'location') : a.removeAttribute('aria-current');
    });
    if (narrow.matches || i < 0) return;
    const r = links[i].getBoundingClientRect(), n = toc.getBoundingClientRect();
    if (r.top < n.top + 30) toc.scrollTop -= n.top + 30 - r.top;
    else if (r.bottom > n.bottom - 30) toc.scrollTop += r.bottom - n.bottom + 30;
  };
  const pick = () => {
    if (performance.now() < lock) return;
    let i = 0;
    heads.forEach((h, j) => { if (h && h.getBoundingClientRect().top <= LINE) i = j; });
    if (innerHeight + scrollY >= document.documentElement.scrollHeight - 4) i = heads.length - 1;
    set(i);
  };
  let queued = false;
  const later = () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; pick(); }); } };
  const io = new IntersectionObserver(later, { rootMargin: `-${LINE}px 0px 0px 0px` });
  heads.forEach(h => h && io.observe(h));
  addEventListener('scroll', () => { if (innerHeight + scrollY >= document.documentElement.scrollHeight - 4) later(); }, { passive: true });
  addEventListener('scrollend', () => { lock = 0; later(); });
  links.forEach((a, j) => a.addEventListener('click', () => {
    set(j);
    lock = performance.now() + 1200;
    if (narrow.matches) toc.removeAttribute('open');
  }));
  pick();
})();
