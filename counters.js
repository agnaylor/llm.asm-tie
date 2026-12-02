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
  var io = new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      if (e.isIntersecting) { io.unobserve(e.target); run(e.target); }
    });
  }, { threshold: 0.6 });
  els.forEach(function (el) {
    el.dataset.countTo = parseInt(el.textContent, 10);
    el.textContent = el.dataset.countFrom + '%';
    io.observe(el);
  });
})();
