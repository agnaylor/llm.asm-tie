// Fallback pixel-grid aurora for the hero, used when the watercolor renderer
// (hero.js) can't start. One fragment-shader pass at one texel per
// grid cell; CSS scales it up with image-rendering: pixelated and draws the
// grid lines over it. Follows the pointer a little. Still frame when the
// visitor prefers reduced motion; a gradient when WebGL is missing.
(() => {
  const PITCH = 5;
  const host = document.querySelector('.hero-aurora');
  const canvas = host && host.querySelector('canvas');
  if (!canvas) return;

  const grid = document.getElementById('util-grid');
  if (grid) {
    for (let i = 0; i < 100; i++) {
      const c = document.createElement('i');
      if ([12, 27, 33, 48, 56, 71, 84, 95].includes(i)) c.className = 'on';
      grid.appendChild(c);
    }
  }

  if (window.__watercolor) return;
  const gl = canvas.getContext('webgl', { antialias: false, alpha: false, premultipliedAlpha: false });
  if (!gl) { host.classList.add('fallback'); canvas.remove(); return; }

  const vs = `attribute vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }`;
  const fs = `
precision mediump float;
uniform vec2 res;
uniform float t;
uniform vec3 mouse;

float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p){
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
             mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}
float fbm(vec2 p){ float v = 0.0, a = 0.5; for (int i = 0; i < 4; i++){ v += a * noise(p); p *= 2.03; a *= 0.5; } return v; }

vec3 pal(float x){
  x = clamp(x, 0.0, 1.0) * 5.0;
  vec3 c0 = vec3(0.949, 0.757, 0.306);
  vec3 c1 = vec3(0.933, 0.541, 0.235);
  vec3 c2 = vec3(0.886, 0.341, 0.298);
  vec3 c3 = vec3(0.706, 0.369, 0.659);
  vec3 c4 = vec3(0.541, 0.435, 0.878);
  vec3 c5 = vec3(0.357, 0.553, 0.937);
  if (x < 1.0) return mix(c0, c1, x);
  if (x < 2.0) return mix(c1, c2, x - 1.0);
  if (x < 3.0) return mix(c2, c3, x - 2.0);
  if (x < 4.0) return mix(c3, c4, x - 3.0);
  return mix(c4, c5, x - 4.0);
}

void main(){
  vec2 uv = gl_FragCoord.xy / res;
  float aspect = res.x / res.y;
  float n = fbm(vec2(uv.x * 2.2 + t * 0.035, t * 0.05));

  vec2 m = mouse.xy;
  float md = length((uv - m) * vec2(aspect, 1.0));
  float lift = mouse.z * 0.10 * exp(-md * md * 9.0);

  float c1 = 0.30 + 0.13 * sin(uv.x * 2.7 + t * 0.13) + 0.12 * (n - 0.5) + lift;
  float w1 = 0.085 + 0.035 * sin(uv.x * 4.6 - t * 0.21);
  float d1 = (uv.y - c1) / w1;
  float a1 = exp(-d1 * d1 * 1.3);

  float c2 = 0.15 + 0.07 * sin(uv.x * 3.9 - t * 0.11 + 1.7) + 0.08 * (fbm(vec2(uv.x * 3.0 - t * 0.04, 4.0)) - 0.5) + lift * 0.6;
  float w2 = 0.07 + 0.03 * sin(uv.x * 6.1 + t * 0.17 + 0.6);
  float d2 = (uv.y - c2) / w2;
  float a2 = exp(-d2 * d2 * 1.6);

  float body = smoothstep(c2 + 0.02, c2 - 0.22, uv.y) * 0.35;

  float hue = uv.x * 0.95 + 0.10 * sin(t * 0.06) + (uv.y - 0.25) * 0.35;
  vec3 col = pal(hue) * a1 + pal(hue + 0.12) * a2 * 0.85 + pal(hue + 0.2) * body;

  vec2 cell = floor(gl_FragCoord.xy);
  float tw = hash(cell + floor(t * 0.7));
  col *= 0.82 + 0.28 * tw;

  col *= smoothstep(0.82, 0.38, uv.y);
  col += mouse.z * 0.10 * exp(-md * md * 40.0) * pal(m.x);

  vec3 bg = vec3(0.075, 0.075, 0.11);
  gl_FragColor = vec4(bg + col * 0.92, 1.0);
}`;

  const sh = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  let prog;
  try {
    prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs));
    gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  } catch (e) { host.classList.add('fallback'); canvas.remove(); return; }
  gl.useProgram(prog);

  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, 'p');
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const uRes = gl.getUniformLocation(prog, 'res');
  const uT = gl.getUniformLocation(prog, 't');
  const uMouse = gl.getUniformLocation(prog, 'mouse');

  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const mouse = { x: 0.5, y: 0.3, s: 0, ts: 0, tx: 0.5, ty: 0.3 };
  let visible = true, raf = 0;
  const t0 = performance.now() - 40000;

  const resize = () => {
    const r = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(r.width / PITCH));
    const h = Math.max(1, Math.round(r.height / PITCH));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    gl.viewport(0, 0, w, h);
    gl.uniform2f(uRes, w, h);
  };

  const frame = (now) => {
    mouse.x += (mouse.tx - mouse.x) * 0.06;
    mouse.y += (mouse.ty - mouse.y) * 0.06;
    mouse.s += (mouse.ts - mouse.s) * 0.04;
    gl.uniform1f(uT, (now - t0) / 1000);
    gl.uniform3f(uMouse, mouse.x, mouse.y, mouse.s);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    if (visible && !reduce.matches) raf = requestAnimationFrame(frame);
  };
  const start = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(frame); };

  const hero = host.closest('.hero');
  hero.addEventListener('pointermove', (e) => {
    const r = canvas.getBoundingClientRect();
    mouse.tx = (e.clientX - r.left) / r.width;
    mouse.ty = (r.bottom - e.clientY) / r.height;
    mouse.ts = 1;
  }, { passive: true });
  hero.addEventListener('pointerleave', () => { mouse.ts = 0; });

  new ResizeObserver(() => { resize(); if (reduce.matches || !visible) frame(performance.now()); }).observe(canvas);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) start(); }).observe(hero);
  reduce.addEventListener('change', start);
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); cancelAnimationFrame(raf); });
  canvas.addEventListener('webglcontextrestored', () => location.reload());

  resize();
  start();
})();
