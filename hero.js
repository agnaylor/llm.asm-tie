// Hero aurora: Mike Ryan's watercolor renderer (WebGL2). When it can't start,
// aurora.js draws the simpler shader version instead.
import { openWatercolor } from './watercolor.js';

const canvas = document.querySelector('.aurora-canvas');
const hero = canvas && canvas.closest('.hero');
const button = hero && hero.querySelector('.button.primary');
const header = hero && hero.querySelector('.site-header');

let device = null;
try { device = canvas && button && header ? openWatercolor(canvas, button, header) : null; } catch { device = null; }

if (device) {
  window.__watercolor = true;
  canvas.dataset.render = 'watercolor';
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  let visible = true, stop = null;
  const run = () => {
    const want = visible && !reduce.matches;
    if (want && !stop) stop = device.animate();
    if (!want && stop) { stop(); stop = null; }
  };
  const ro = new ResizeObserver(() => device.resize());
  ro.observe(canvas); ro.observe(button); ro.observe(header);
  const copy = button.closest('.hero-copy'); if (copy) ro.observe(copy);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; run(); }).observe(hero);
  reduce.addEventListener('change', run);

  const point = (e) => {
    if (!e.isPrimary) return;
    const r = canvas.getBoundingClientRect();
    device.point((e.clientX - r.left) / r.width, (r.bottom - e.clientY) / r.height,
      e.timeStamp / 1000, e.type === 'pointerdown', e.pointerType === 'pen' ? e.pressure : 0.5);
  };
  for (const ev of ['pointerdown', 'pointermove']) hero.addEventListener(ev, point, { passive: true });
  for (const ev of ['pointerup', 'pointercancel', 'pointerleave']) hero.addEventListener(ev, () => device.leave());
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); if (stop) stop(); stop = null; });
  canvas.addEventListener('webglcontextrestored', () => location.reload());
  device.resize();
  run();
}
