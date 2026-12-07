// Replaces terminal.js: the same typed-command animation
// for the private-subnet terminal, with syntax highlighting that holds while
// it types. Also highlights the static command snippets.
(function () {
  var RULES = [
    ['k', /"(?:[^"\\]|\\.)*"(?=\s*:)/],          // JSON key
    ['s', /"(?:[^"\\]|\\.)*"?/],                 // string, possibly still being typed
    ['u', /https?:\/\/[^\s\\'"]+|\b[\w.-]+\.io\/[^\s\\'"]+|\blocalhost:\d+[^\s\\'"]*/], // URL or image reference
    ['v', /\$[A-Z_]+/],                          // shell variable
    ['f', /(?:^|(?<=\s))--?[A-Za-z][\w-]*/],     // flag
    ['n', /\b\d+(?:\.\d+)?(?::\d+)?\b/],         // number or port pair
    ['c', /\b(?:curl|docker)\b/],                // command
    ['p', /[{}\[\],:]|\\$/m]                     // punctuation and line continuations
  ];
  var ALL = new RegExp(RULES.map(function (r) { return '(' + r[1].source + ')'; }).join('|'), 'gm');
  function esc(s) { return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
  function hl(text) {
    var out = '', last = 0, m;
    ALL.lastIndex = 0;
    while ((m = ALL.exec(text))) {
      if (!m[0]) { ALL.lastIndex++; continue; }
      var kind = '';
      for (var i = 0; i < RULES.length; i++) if (m[i + 1] !== undefined) { kind = RULES[i][0]; break; }
      out += esc(text.slice(last, m.index)) + '<span class="t-' + kind + '">' + esc(m[0]) + '</span>';
      last = m.index + m[0].length;
    }
    return out + esc(text.slice(last));
  }

  document.querySelectorAll('pre.snippet code').forEach(function (el) { el.innerHTML = hl(el.textContent); });

  // a model picker rewrites the command beside it; an option's data-flags
  // (a volume, say) go in before the image
  document.querySelectorAll('[data-image-pick]').forEach(function (sel) {
    var code = sel.closest('.cmd').querySelector('code');
    function show() {
      var opt = sel.options[sel.selectedIndex];
      if (!opt) return;
      var flags = opt.getAttribute('data-flags');
      code.innerHTML = hl('docker run --rm -p 8080:8080 ' + (flags ? flags + ' ' : '') + 'ghcr.io/jpr5/tie:' + opt.value);
    }
    sel.addEventListener('change', show);
    show();   // a browser may restore another choice on reload
  });

  // copy buttons beside a command
  document.querySelectorAll('[data-copy]').forEach(function (btn) {
    var src = btn.parentNode.querySelector('code');
    if (!src) return;
    btn.addEventListener('click', function () {
      var text = src.textContent;
      var status = btn.parentNode.querySelector('[data-copy-status]');
      function ok() {
        btn.textContent = 'Copied'; btn.classList.add('ok');
        if (status) status.textContent = 'Command copied';
        setTimeout(function () { btn.textContent = 'Copy'; btn.classList.remove('ok'); if (status) status.textContent = ''; }, 1600);
      }
      function select() { var r = document.createRange(); r.selectNodeContents(src); var sel = getSelection(); sel.removeAllRanges(); sel.addRange(r); }
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(ok, select);
      else select();
    });
  });

  var code = document.querySelector('.demo-window.terminal .term code');
  if (!code) return;
  var pre = code.parentNode;
  var p = code.querySelector('.p'), o = code.querySelector('.o'), c = code.querySelector('.c');
  if (!p || !o || !c) return;
  var cmd = '', node = p.nextSibling;
  for (; node && node !== o; node = node.nextSibling) cmd += node.textContent;
  cmd = cmd.replace(/^ /, '').replace(/\n+$/, '');
  var outText = o.textContent, outLines = outText.split('\n');
  var note = c.textContent;

  // a continued line gets the shell's "> " prompt, as bash prints it
  function shell(text) { return hl(text).replace(/\n/g, '\n<span class="t-g">&gt; </span>'); }
  function el(cls, html) { var s = document.createElement('span'); if (cls) s.className = cls; if (html) s.innerHTML = html; return s; }
  function nl() { return document.createTextNode('\n'); }
  function prompt() { var q = p.cloneNode(true); q.className = 'p'; return q; }
  var cur = el('cur');

  // the finished session: command, response, a comment, and a waiting prompt
  function settle() {
    code.textContent = '';
    [p, el('', ' ' + shell(cmd)), nl(), el('o', hl(outText)), nl(),
      prompt(), document.createTextNode(' '), el('c', esc(note)), nl(), prompt(), document.createTextNode(' '), cur
    ].forEach(function (n) { code.appendChild(n); });
  }
  settle();
  // on a narrow screen the session scrolls sideways, so the keyboard can reach it
  if (pre.scrollWidth > pre.clientWidth) { pre.tabIndex = 0; pre.setAttribute('role', 'region'); pre.setAttribute('aria-label', 'Terminal session, scrolls sideways'); }
  if (!('IntersectionObserver' in window)) return;
  if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

  // keep the box its final size while it plays
  pre.style.minHeight = pre.offsetHeight + 'px';
  var typed = el('', ' ');
  code.textContent = '';
  [p, typed, cur].forEach(function (n) { code.appendChild(n); });

  function wait(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  var done = false;
  // types by the clock, so a throttled timer shows more characters per tick
  // and the whole command still takes the same time
  async function type(length, msPerChar, render) {
    var start = performance.now(), n = 0;
    while (n < length && !done) {
      n = Math.min(length, Math.floor((performance.now() - start) / msPerChar) + 1);
      render(n);
      await wait(16);
    }
  }
  async function play() {
    await type(cmd.length, 11, function (n) { typed.innerHTML = ' ' + shell(cmd.slice(0, n)); });
    if (done) return;
    await wait(500);
    code.removeChild(cur);
    var out = el('o');
    code.appendChild(nl());
    code.appendChild(out);
    for (var j = 0; j < outLines.length && !done; j++) {
      out.innerHTML = hl(outLines.slice(0, j + 1).join('\n'));
      await wait(70);
    }
    if (done) return;
    await wait(350);
    var say = el('c');
    [nl(), prompt(), document.createTextNode(' '), say, cur].forEach(function (n) { code.appendChild(n); });
    await wait(500);
    await type(note.length, 24, function (n) { say.textContent = note.slice(0, n); });
    if (done) return;
    await wait(400);
    settle();
  }
  // play when half visible; if the page jumped past it, just show it
  var io = new IntersectionObserver(function (entries) {
    var e = entries[0];
    if (e.isIntersecting && (e.intersectionRatio >= 0.5 || e.boundingClientRect.top < 0)) { io.disconnect(); play(); }
    else if (!e.isIntersecting && e.boundingClientRect.top < 0) { io.disconnect(); done = true; settle(); }
  }, { threshold: [0, 0.1, 0.5] });
  io.observe(pre);
})();
