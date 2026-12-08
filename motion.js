// Scroll choreography for the article. Tags each piece with a reveal
// type, then adds .in when it scrolls into view; article.css does the rest.
// Content is visible by default: nothing hides unless this script runs.
(function () {
  if (!('IntersectionObserver' in window)) return;
  var article = document.querySelector('.article');
  if (!article) return;
  var calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var types = [
    ['.article > h2', 'head'], ['.article > .lede', 'lede'], ['.article > .demo-window', 'window'],
    ['.article > .matrix-wrap', 'matrix'], ['.article > .spec', 'list'], ['.article > .bench-sheet', 'list'], ['.article > .stats', 'list'], ['.article > .images', 'window'], ['.article > .closing', 'list'], ['.article > .runit', 'list'], ['.article > .cards', 'list'], ['.article > .status', 'status'], ['.article > .choose', 'status']
  ];
  var els = [];
  types.forEach(function (t) {
    document.querySelectorAll(t[0]).forEach(function (el) { el.dataset.reveal = t[1]; els.push(el); });
  });
  // the heading's text is clipped on an inner span, so the heading itself keeps
  // a visible box for the observer
  article.querySelectorAll('[data-reveal="head"]').forEach(function (h) {
    var span = document.createElement('span');
    span.className = 'hl';
    while (h.firstChild) span.appendChild(h.firstChild);
    h.appendChild(span);
  });
  function index(nodes, prop, reverse) {
    var n = nodes.length;
    nodes.forEach(function (el, i) { el.style.setProperty(prop, reverse ? n - 1 - i : i); });
  }
  article.querySelectorAll('[data-reveal="list"]').forEach(function (el) { index(Array.from(el.children), '--i'); });
  index(article.querySelectorAll('.matrix tr'), '--i');
  index(article.querySelectorAll('.status li'), '--i');
  index(article.querySelectorAll('.choose li'), '--i');
  index(article.querySelectorAll('.layer.ghost'), '--i', true);   // kernel first, packages last
  index(article.querySelectorAll('.util-grid i.on'), '--i');

  function count(el) {
    var to = +el.textContent, start = null;
    el.textContent = '0';
    function step(now) {
      if (start === null) start = now;
      var t = Math.min(1, (now - start) / 1300);
      el.textContent = Math.round(to * (1 - Math.pow(1 - t, 4)));
      if (t < 1) requestAnimationFrame(step);
    }
    setTimeout(function () { requestAnimationFrame(step); }, 250);
  }
  function show(el, animate) {
    el.classList.add('in');
    if (animate && !calm) el.querySelectorAll('[data-count]').forEach(count);
  }

  document.documentElement.classList.add('motion');
  if (calm) document.documentElement.classList.add('calm');
  var io = new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      if (e.isIntersecting) { io.unobserve(e.target); show(e.target, true); }
      else if (e.boundingClientRect.top < 0) { io.unobserve(e.target); show(e.target, false); }  // jumped past it
    });
  }, { threshold: 0.2, rootMargin: '0px 0px -8% 0px' });
  els.forEach(function (el) { io.observe(el); });
  // a fast scroll or a jump can carry a piece past the viewport between two
  // observer frames; anything already above the fold is simply shown
  var pending = false;
  function sweep() {
    pending = false;
    els = els.filter(function (el) {
      if (el.classList.contains('in')) return false;
      if (el.getBoundingClientRect().top < 0) { io.unobserve(el); show(el, false); return false; }
      return true;
    });
    if (!els.length) window.removeEventListener('scroll', onScroll);
  }
  function onScroll() { if (!pending) { pending = true; requestAnimationFrame(sweep); } }
  window.addEventListener('scroll', onScroll, { passive: true });
})();
