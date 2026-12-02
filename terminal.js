// Plays the private-subnet terminal when it scrolls into view: types the
// command, pauses, prints the answer a line at a time, then the comment.
(function () {
  var code = document.querySelector('.demo-window.terminal .term code');
  if (!code || !('IntersectionObserver' in window)) return;
  if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  var pre = code.parentNode;
  var p = code.querySelector('.p'), o = code.querySelector('.o'), c = code.querySelector('.c');
  if (!p || !o || !c) return;
  var cmd = '', node = p.nextSibling;
  for (; node && node !== o; node = node.nextSibling) cmd += node.textContent;
  var gap = cmd.match(/\n*$/)[0];
  cmd = cmd.slice(0, cmd.length - gap.length);
  var outLines = o.textContent.split('\n');
  var tail = '';
  for (node = o.nextSibling; node && node !== c; node = node.nextSibling) tail += node.textContent;

  // keep the box its final size while it plays
  pre.style.minHeight = pre.offsetHeight + 'px';
  pre.style.minWidth = pre.offsetWidth + 'px';
  code.textContent = '';
  code.appendChild(p);
  var typed = document.createTextNode(' ');
  code.appendChild(typed);
  var cur = document.createElement('span');
  cur.className = 'cur';
  code.appendChild(cur);

  function wait(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  async function play() {
    var text = cmd.replace(/^ /, '');
    for (var i = 0; i < text.length; i++) {
      typed.textContent = ' ' + text.slice(0, i + 1);
      var ch = text[i];
      await wait(ch === '\n' ? 50 : 6);
    }
    await wait(500);
    code.removeChild(cur);
    code.appendChild(document.createTextNode(gap));
    var out = document.createElement('span');
    out.className = 'o';
    code.appendChild(out);
    for (var j = 0; j < outLines.length; j++) {
      out.textContent += (j ? '\n' : '') + outLines[j];
      await wait(70);
    }
    await wait(350);
    code.appendChild(document.createTextNode(tail));
    code.appendChild(c);
  }
  var io = new IntersectionObserver(function (entries) {
    if (entries[0].isIntersecting) { io.disconnect(); play(); }
  }, { threshold: 0.5 });
  io.observe(pre);
})();
