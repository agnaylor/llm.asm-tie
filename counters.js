// Counts each [data-count-from] number from its start value to the value in
// its text when it scrolls into view, slowing as it nears the end.
(function () {
  var els = document.querySelectorAll('[data-count-from]');
  if (!els.length || !('IntersectionObserver' in window)) return;
  if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  var DURATION = 1800;
  function ease(t) { return 1 - Math.pow(1 - t, 4); }
  function run(el) {
    var from = +el.dataset.countFrom, to = +el.dataset.countTo, start = null;
    function step(now) {
      if (start === null) start = now;
      var t = Math.min(1, (now - start) / DURATION);
      el.textContent = Math.round(from + (to - from) * ease(t)) + '%';
      if (t < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }
  // play when half visible; if the page jumped past it, just show the value
  var io = new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      if (e.isIntersecting && (e.intersectionRatio >= 0.5 || e.boundingClientRect.top < 0)) { io.unobserve(e.target); run(e.target); }
      else if (!e.isIntersecting && e.boundingClientRect.top < 0) {
        io.unobserve(e.target); e.target.textContent = e.target.dataset.countTo + '%';
      }
    });
  }, { threshold: [0, 0.1, 0.5] });
  els.forEach(function (el) {
    el.dataset.countTo = parseInt(el.textContent, 10);
    el.textContent = el.dataset.countFrom + '%';
    io.observe(el);
  });
})();
