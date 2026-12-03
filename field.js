// Hero background, compute field: a square field of blocks, seen in perspective
// from just outside one corner, rendered at a third of screen resolution and
// scaled up pixelated. Lanes take the site's ramp from gold on the left to
// blue on the right. Pulses of work roll down some lanes toward the viewer,
// and now and then a job lands somewhere in the field and sends a ring
// out through the blocks. The pointer is part of it: the blocks under it rise
// and light up, a click or tap drops a job where you point, and moving it
// turns and lifts the camera.
function createScene(canvas, pointer) {
  const gl = canvas.getContext('webgl', { antialias: true, alpha: false, depth: true, powerPreference: 'low-power' });
  if (!gl) return null;
  const N = 64, RIPS = 8;

  const vs = `
attribute vec3 a_corner;
attribute vec3 a_cell;
uniform mat4 u_mvp;
uniform vec3 u_eye;
uniform float u_t;
uniform float u_n;
uniform vec3 u_hover;
uniform vec4 u_rip[${RIPS}];
varying vec3 v_col;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
vec3 ramp(float x) {
  x = clamp(x, 0.0, 1.0) * 5.0;
  vec3 c0 = vec3(0.949, 0.757, 0.306), c1 = vec3(0.933, 0.541, 0.235), c2 = vec3(0.886, 0.341, 0.298);
  vec3 c3 = vec3(0.706, 0.369, 0.659), c4 = vec3(0.541, 0.435, 0.878), c5 = vec3(0.357, 0.553, 0.937);
  if (x < 1.0) return mix(c0, c1, x);
  if (x < 2.0) return mix(c1, c2, x - 1.0);
  if (x < 3.0) return mix(c2, c3, x - 2.0);
  if (x < 4.0) return mix(c3, c4, x - 3.0);
  return mix(c4, c5, x - 4.0);
}
void main() {
  vec2 c = a_cell.xy;
  vec2 cc = c + 0.5;
  float face = a_cell.z;
  float lane = hash(vec2(c.y, 3.17));
  float busy = step(0.68, hash(vec2(c.y, 8.31)));
  float speed = 2.2 + 3.0 * lane;
  float period = 34.0 + 30.0 * hash(vec2(c.y, 1.91));
  float since = mod(c.x + u_t * speed + lane * 211.0, period); // heads travel toward the viewer
  float pulse = busy * exp(-since * 0.16) * step(since, period);
  float swell = 0.5 + 0.5 * sin((c.x + c.y) * 0.09 - u_t * 0.22);
  float skyline = 0.12 + 0.42 * floor(hash(c) * 4.0) / 4.0 * hash(c + 7.3);

  // rings from jobs dropped into the field
  float ring = 0.0;
  for (int i = 0; i < ${RIPS}; i++) {
    vec4 r = u_rip[i];
    float age = u_t - r.z;
    if (age > 0.0 && age < 12.0) {
      float d = distance(cc, r.xy);
      float front = (d - age * 7.5) / 2.6;
      ring += r.w * exp(-front * front) * exp(-age * 0.32) * (0.35 + 0.65 * exp(-d * 0.015));
    }
  }
  // the blocks under the pointer
  vec2 dh = cc - u_hover.xy;
  float lens = u_hover.z * exp(-dot(dh, dh) / 30.0);

  float hgt = skyline + 0.14 * swell + 1.9 * pulse + 1.3 * ring + 1.2 * lens;
  hgt = max(0.125, floor(hgt * 16.0 + 0.5) / 16.0);

  vec3 p = vec3(c.x + 0.11 + a_corner.x * 0.78, a_corner.y * hgt, c.y + 0.11 + a_corner.z * 0.78);
  gl_Position = u_mvp * vec4(p, 1.0);

  vec3 bg = vec3(0.075, 0.075, 0.11);
  vec3 hue = ramp(c.y / u_n * 1.45 - 0.18);
  // idle blocks carry their lane colour at low brightness, breathing with the swell
  vec3 idle = mix(vec3(0.15, 0.13, 0.22), hue, 0.42 + 0.16 * swell) * (0.7 + 0.22 * swell);
  float lit = clamp(pulse * 1.6 + ring * 1.5 + lens * 1.1, 0.0, 1.0);
  vec3 hot = hue * 1.18 + vec3(0.06, 0.04, 0.02);
  vec3 top = mix(idle, mix(hot, vec3(1.0, 0.96, 0.88), lit * lit * 0.28), lit);
  float shade = face < 0.5 ? 1.0 : (face < 1.5 ? mix(0.5, 0.8, lit) : mix(0.32, 0.62, lit));
  if (face > 0.5) shade *= 0.4 + 0.6 * a_corner.y;
  vec3 col = top * shade;
  float dist = length(p - u_eye);
  float fog = smoothstep(34.0, 112.0, dist);
  v_col = mix(col, bg, fog);
}`;
  // The bottom edge fades into the page at full resolution, on an eased
  // curve so there's no visible band where the fade starts or ends.
  const fs = `
precision highp float;
varying vec3 v_col;
uniform float u_h;
uniform float u_cell;
void main() {
  vec3 bg = vec3(0.075, 0.075, 0.11);
  float y = gl_FragCoord.y / u_h;                // 0 at the bottom edge
  float e = smoothstep(0.0, 0.3, y);
  e = e * e * (3.0 - 2.0 * e);                   // smootherstep-like ease
  gl_FragColor = vec4(mix(bg, v_col, e), 1.0);
}`;

  const sh = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);

  // top face, the face toward -x, the face toward -z: the three a corner camera sees
  const faces = [
    [[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 0], [1, 1, 1], [0, 1, 1]],
    [[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 0], [0, 1, 1], [0, 0, 1]],
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0], [1, 1, 0], [0, 1, 0]],
  ];
  const data = new Float32Array(N * N * 18 * 6);
  let o = 0;
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) for (let f = 0; f < 3; f++) for (const v of faces[f]) {
    data[o++] = v[0]; data[o++] = v[1]; data[o++] = v[2]; data[o++] = i; data[o++] = j; data[o++] = f;
  }
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  const aCorner = gl.getAttribLocation(prog, 'a_corner'), aCell = gl.getAttribLocation(prog, 'a_cell');
  gl.enableVertexAttribArray(aCorner); gl.vertexAttribPointer(aCorner, 3, gl.FLOAT, false, 24, 0);
  gl.enableVertexAttribArray(aCell); gl.vertexAttribPointer(aCell, 3, gl.FLOAT, false, 24, 12);
  const uMvp = gl.getUniformLocation(prog, 'u_mvp'), uEye = gl.getUniformLocation(prog, 'u_eye');
  const uT = gl.getUniformLocation(prog, 'u_t'), uN = gl.getUniformLocation(prog, 'u_n');
  const uHover = gl.getUniformLocation(prog, 'u_hover'), uRip = gl.getUniformLocation(prog, 'u_rip');
  const uH = gl.getUniformLocation(prog, 'u_h'), uCell = gl.getUniformLocation(prog, 'u_cell');
  gl.uniform1f(uN, N);
  gl.enable(gl.DEPTH_TEST);
  gl.clearColor(0.075, 0.075, 0.11, 1);

  const perspective = (fovy, aspect, near, far) => {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
  };
  const basis = (e, c, up) => {
    let zx = e[0] - c[0], zy = e[1] - c[1], zz = e[2] - c[2];
    let l = Math.hypot(zx, zy, zz); zx /= l; zy /= l; zz /= l;
    let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
    l = Math.hypot(xx, xy, xz); xx /= l; xy /= l; xz /= l;
    const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    return [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]];
  };
  const lookAt = (e, b) => {
    const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = b;
    return [xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
      -(xx * e[0] + xy * e[1] + xz * e[2]), -(yx * e[0] + yy * e[1] + yz * e[2]), -(zx * e[0] + zy * e[1] + zz * e[2]), 1];
  };
  const mul = (a, b) => {
    const r = new Array(16);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
      r[j * 4 + i] = a[i] * b[j * 4] + a[4 + i] * b[j * 4 + 1] + a[8 + i] * b[j * 4 + 2] + a[12 + i] * b[j * 4 + 3];
    }
    return r;
  };

  const LENS_SHIFT = 0.22;
  let w = 1, h = 1, yaw = 0, lift = 0, clock = 14;
  let cam = null;                       // eye, basis, f, aspect of the last frame
  const hover = [32, 32, 0];            // smoothed ground point and strength
  const rips = new Float32Array(RIPS * 4);
  let ripNext = 0, nextAmbient = 1.2, lastDown = pointer.down;
  for (let i = 0; i < RIPS; i++) rips[i * 4 + 2] = -100;

  const camera = () => {
    const aspect = w / h;
    // keep the field's far edge near the middle of the screen at any aspect
    const fov = aspect < 1 ? 0.75 : 0.56;
    const target = [40, 0, 40], r = 44 * Math.SQRT2, a = Math.PI * 1.25 + yaw;
    const eye = [target[0] + Math.cos(a) * r, 10.5 + lift, target[2] + Math.sin(a) * r];
    return { eye, b: basis(eye, target, [0, 1, 0]), fov, aspect, f: 1 / Math.tan(fov / 2) };
  };
  // where the pointer meets the tops of the idle blocks, in cell units
  const ground = (px, py) => {
    if (!cam) return null;
    const nx = px * 2 - 1, ny = 1 - py * 2;
    const vx = nx * cam.aspect / cam.f, vy = (ny + LENS_SHIFT) / cam.f;
    const [X, Y, Z] = cam.b;
    const dx = vx * X[0] + vy * Y[0] - Z[0], dy = vx * X[1] + vy * Y[1] - Z[1], dz = vx * X[2] + vy * Y[2] - Z[2];
    if (dy > -1e-3) return null;
    const s = (0.35 - cam.eye[1]) / dy;
    const gx = cam.eye[0] + s * dx, gz = cam.eye[2] + s * dz;
    if (gx < -2 || gz < -2 || gx > N + 2 || gz > N + 2) return null;
    return [gx, gz];
  };
  const drop = (x, z, amp) => {
    const k = ripNext * 4; ripNext = (ripNext + 1) % RIPS;
    rips[k] = x; rips[k + 1] = z; rips[k + 2] = clock; rips[k + 3] = amp;
  };

  return {
    pitch: 5,
    resize(nw, nh, cell) { w = nw; h = nh; gl.viewport(0, 0, w, h); gl.uniform1f(uH, h); gl.uniform1f(uCell, cell); cam = camera(); },
    update(dt) {
      clock += dt;
      const ty = pointer.inside ? (pointer.x - 0.5) * 0.14 : 0;
      const tl = pointer.inside ? (0.5 - pointer.y) * 1.8 : 0;
      yaw += (ty - yaw) * Math.min(1, dt * 0.9);
      lift += (tl - lift) * Math.min(1, dt * 0.9);
      const g = pointer.inside ? ground(pointer.x, pointer.y) : null;
      if (g) {
        const k = Math.min(1, dt * 4);
        hover[0] += (g[0] - hover[0]) * k; hover[1] += (g[1] - hover[1]) * k;
        hover[2] += (1 - hover[2]) * Math.min(1, dt * 1.5);
      } else hover[2] += (0 - hover[2]) * Math.min(1, dt * 3);
      if (pointer.down !== lastDown) {
        lastDown = pointer.down;
        const p = ground(pointer.x, pointer.y);
        if (p) drop(p[0], p[1], 1.1);
      }
      nextAmbient -= dt;
      if (nextAmbient <= 0) {
        nextAmbient = 5 + Math.random() * 5;
        drop(10 + Math.random() * 44, 10 + Math.random() * 44, 0.55 + Math.random() * 0.25);
      }
    },
    still() {
      for (let i = 0; i < RIPS; i++) rips[i * 4 + 2] = -100;
      drop(30, 26, 1); rips[2] = clock - 1.1;
      drop(48, 40, 0.8); rips[6] = clock - 0.5;
    },
    draw() {
      cam = camera();
      const proj = perspective(cam.fov, cam.aspect, 0.5, 220);
      proj[9] = LENS_SHIFT; // lens shift: slide the image down so the field sits under the copy
      gl.uniformMatrix4fv(uMvp, false, mul(proj, lookAt(cam.eye, cam.b)));
      gl.uniform3f(uEye, cam.eye[0], cam.eye[1], cam.eye[2]);
      gl.uniform1f(uT, clock);
      gl.uniform3f(uHover, hover[0], hover[1], hover[2]);
      gl.uniform4fv(uRip, rips);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.drawArrays(gl.TRIANGLES, 0, N * N * 18);
    },
  };
}

// Driver: renders at the screen's own resolution and keeps the
// animation cheap. It draws at most 30 frames a second while any of the
// hero is on screen, and stops entirely once the hero has scrolled off or
// the tab is hidden, so the rest of the page scrolls without it; draws a single
// still frame when the visitor prefers reduced motion, and falls back to a
// static CSS background if WebGL can't start. Pointer events only record
// coordinates; the layout is read at most once per drawn frame.
// window.__heroPerf() reports script ms per drawn frame.
(() => {
  const host = document.querySelector('.hero-bg');
  const canvas = host && host.querySelector('canvas');
  if (!canvas) return;
  const hero = host.closest('.hero');
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const pointer = { x: 0.5, y: 0.5, inside: false, down: 0, moved: 0 };
  const FRAME_MS = 1000 / 30;

  let scene = null;
  try { scene = createScene(canvas, pointer); } catch (e) { console.warn('hero background unavailable:', e); }
  if (!scene) { host.classList.add('fallback'); canvas.remove(); return; }
  host.style.setProperty('--pitch', scene.pitch + 'px');

  let W = 0, H = 0;
  const resize = () => {
    const r = host.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (w === W && h === H) return false;
    W = w; H = h;
    canvas.width = w; canvas.height = h;
    scene.resize(w, h, scene.pitch * dpr);
    return true;
  };

  const perf = { s: new Float32Array(240), i: 0, n: 0 };
  window.__heroPerf = () => {
    let sum = 0, max = 0;
    for (let k = 0; k < perf.n; k++) { sum += perf.s[k]; max = Math.max(max, perf.s[k]); }
    return { msPerFrame: perf.n ? +(sum / perf.n).toFixed(3) : 0, maxMs: +max.toFixed(3), frames: perf.n, grid: [W, H] };
  };

  // pointer: events store client coordinates; they're mapped once per frame
  let cx = 0, cy = 0, fresh = false;
  const mapPointer = () => {
    if (!fresh) return;
    fresh = false;
    const r = canvas.getBoundingClientRect();   // the canvas can sit offset inside the host
    pointer.x = (cx - r.left) / r.width;
    pointer.y = (cy - r.top) / r.height;
  };
  const note = (e) => { cx = e.clientX; cy = e.clientY; fresh = true; pointer.inside = true; };
  hero.addEventListener('pointermove', (e) => { if (e.isPrimary) { note(e); pointer.moved++; } }, { passive: true });
  hero.addEventListener('pointerdown', (e) => { if (e.isPrimary) { note(e); mapPointer(); pointer.down++; } }, { passive: true });
  hero.addEventListener('pointerleave', () => { pointer.inside = false; });
  addEventListener('scroll', () => { fresh = pointer.inside; }, { passive: true });

  let raf = 0, last = 0, t = 0, visible = true, acc = 0;
  const running = () => visible && !reduce.matches && !document.hidden;
  const tick = (now) => {
    raf = running() ? requestAnimationFrame(tick) : 0;
    const dt = last ? Math.min(0.1, (now - last) / 1000) : 1 / 30;
    last = now; acc += dt * 1000;
    if (acc < FRAME_MS) return;
    const step = Math.min(0.1, acc / 1000); acc = acc % FRAME_MS;
    t += step;
    const a = performance.now();
    mapPointer();
    scene.update(step, t);
    scene.draw(t);
    perf.s[perf.i] = performance.now() - a; perf.i = (perf.i + 1) % perf.s.length; perf.n = Math.min(perf.s.length, perf.n + 1);
  };
  const still = () => { if (scene.still) scene.still(); scene.draw(t); };
  const start = () => {
    if (running()) { if (!raf) { last = 0; acc = FRAME_MS; raf = requestAnimationFrame(tick); } }
    else { cancelAnimationFrame(raf); raf = 0; if (reduce.matches) still(); }
  };

  // paused (off screen) or reduced motion: still put a frame on the canvas
  new ResizeObserver(() => { if (resize() && !running()) { if (reduce.matches) still(); else scene.draw(t); } }).observe(host);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; start(); }).observe(hero);
  reduce.addEventListener('change', start);
  document.addEventListener('visibilitychange', start);
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); cancelAnimationFrame(raf); raf = 0; });
  canvas.addEventListener('webglcontextrestored', () => location.reload());

  resize();
  if (reduce.matches) still(); else start();
})();
