// "On this page" on the /models/ pages: a sticky sidebar on wide screens, a floating
// "Contents" button on narrow ones; highlights the section in view.
(() => {
  const toc = document.querySelector('.toc');
  if (!toc) return;
  const nav = toc.querySelector('nav');
  const links = [...toc.querySelectorAll('a[href^="#"]')];
  const heads = links.map(a => document.getElementById(decodeURIComponent(a.hash.slice(1))));
  const narrow = matchMedia('(max-width: 959px)');
  const fit = () => narrow.matches ? toc.removeAttribute('open') : toc.setAttribute('open', '');
  fit();
  narrow.addEventListener('change', fit);
  toc.querySelector('summary').addEventListener('click', e => { if (!narrow.matches) e.preventDefault(); });

  // Keep the current entry visible inside the list (the sidebar, or the open panel).
  const reveal = i => {
    if (i < 0) return;
    const box = narrow.matches ? nav : toc;
    const r = links[i].getBoundingClientRect(), n = box.getBoundingClientRect();
    if (!n.height) return;
    if (r.top < n.top + 30) box.scrollTop -= n.top + 30 - r.top;
    else if (r.bottom > n.bottom - 30) box.scrollTop += r.bottom - n.bottom + 30;
  };

  const LINE = 120;  // a heading is current once its top passes this far from the top of the window
  let current = -1, lock = 0;
  const set = i => {
    if (i === current) return;
    current = i;
    links.forEach((a, j) => {
      a.classList.toggle('active', j === i);
      j === i ? a.setAttribute('aria-current', 'location') : a.removeAttribute('aria-current');
    });
    reveal(i);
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

  // The narrow-screen panel: show the current entry when it opens; close on Escape or a click outside.
  toc.addEventListener('toggle', () => { if (narrow.matches && toc.open) reveal(current); });
  document.addEventListener('click', e => { if (narrow.matches && toc.open && !toc.contains(e.target)) toc.removeAttribute('open'); });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && narrow.matches && toc.open) { toc.removeAttribute('open'); toc.querySelector('summary').focus(); }
  });
  pick();
})();

// "Stand it up": one tab per platform. Without JavaScript every panel shows, one after another.
// The last platform picked is kept across model pages; a link to a panel (#stand-aws) or to a
// recipe inside one (#aws-ami) opens that tab.
(() => {
  const box = document.querySelector('[data-platforms]');
  const list = box && box.querySelector('.platform-tabs');
  if (!list) return;
  const tabs = [...list.querySelectorAll('[role="tab"]')];
  const panels = tabs.map(t => document.getElementById(t.getAttribute('aria-controls')));
  const KEY = 'tie.platform';
  const load = () => { try { return localStorage.getItem(KEY); } catch (e) { return null; } };
  const save = v => { try { localStorage.setItem(KEY, v); } catch (e) { /* private mode, storage off */ } };

  const show = i => tabs.forEach((t, j) => {
    const on = j === i;
    t.setAttribute('aria-selected', String(on));
    t.tabIndex = on ? 0 : -1;
    panels[j].hidden = !on;
  });
  // The tab holding the element the address points at, or -1.
  const target = () => {
    const id = decodeURIComponent(location.hash.slice(1));
    const el = id && document.getElementById(id);
    const i = el ? panels.findIndex(p => p.contains(el)) : -1;
    return i < 0 ? null : { i, el: panels[i] === el ? list : el };
  };
  const follow = instant => {
    const t = target();
    if (!t) return false;
    show(t.i);
    t.el.scrollIntoView(instant === true ? { behavior: 'instant' } : undefined);
    return true;
  };

  panels.forEach((p, i) => { p.setAttribute('role', 'tabpanel'); p.setAttribute('aria-labelledby', tabs[i].id); });
  list.hidden = false;
  box.classList.add('tabbed');
  if (!follow(true)) {
    const i = tabs.findIndex(t => t.dataset.platform === load());
    show(i < 0 ? 0 : i);
  }
  addEventListener('hashchange', follow);

  const pick = (i, focus) => {
    show(i);
    save(tabs[i].dataset.platform);
    if (focus) tabs[i].focus();
  };
  tabs.forEach((t, i) => t.addEventListener('click', () => pick(i)));
  list.addEventListener('keydown', e => {
    const i = tabs.indexOf(document.activeElement);
    if (i < 0) return;
    const n = tabs.length;
    const j = { ArrowRight: (i + 1) % n, ArrowLeft: (i - 1 + n) % n, Home: 0, End: n - 1 }[e.key];
    if (j === undefined) return;
    e.preventDefault();
    pick(j, true);
  });
})();

// arm64 | x86-64 inside a recipe. Without JavaScript every command shows under its label.
// Picking one picks it in every recipe on the page, and is kept across model pages.
(() => {
  const boxes = [...document.querySelectorAll('[data-arch-switch]')];
  if (!boxes.length) return;
  const KEY = 'tie.arch';
  const load = () => { try { return localStorage.getItem(KEY); } catch (e) { return null; } };
  const save = v => { try { localStorage.setItem(KEY, v); } catch (e) { /* private mode, storage off */ } };
  const sets = boxes.map(box => {
    const list = box.querySelector('.arch-tabs');
    const tabs = [...list.querySelectorAll('[role="tab"]')];
    const panels = tabs.map(t => document.getElementById(t.getAttribute('aria-controls')));
    panels.forEach((p, i) => { p.setAttribute('role', 'tabpanel'); p.setAttribute('aria-labelledby', tabs[i].id); });
    list.hidden = false;
    box.classList.add('tabbed');
    return { list, tabs, panels };
  });
  const show = arch => sets.forEach(({ tabs, panels }) => {
    const i = Math.max(0, tabs.findIndex(t => t.dataset.arch === arch));
    tabs.forEach((t, j) => {
      const on = j === i;
      t.setAttribute('aria-selected', String(on));
      t.tabIndex = on ? 0 : -1;
      panels[j].hidden = !on;
    });
  });
  show(load());
  sets.forEach(({ list, tabs }) => {
    const pick = (i, focus) => {
      show(tabs[i].dataset.arch);
      save(tabs[i].dataset.arch);
      if (focus) tabs[i].focus();
    };
    tabs.forEach((t, i) => t.addEventListener('click', () => pick(i)));
    list.addEventListener('keydown', e => {
      const i = tabs.indexOf(document.activeElement);
      if (i < 0) return;
      const n = tabs.length;
      const j = { ArrowRight: (i + 1) % n, ArrowLeft: (i - 1 + n) % n, Home: 0, End: n - 1 }[e.key];
      if (j === undefined) return;
      e.preventDefault();
      pick(j, true);
    });
  });
})();

// Fast enough?: only the recommended and best-measured rows until "Show all" is pressed.
// Without JavaScript every row shows and the button stays hidden.
(() => {
  document.querySelectorAll('.more-toggle[aria-controls]').forEach(btn => {
    const table = document.getElementById(btn.getAttribute('aria-controls'));
    if (!table) return;
    const set = open => {
      table.classList.toggle('folded', !open);
      btn.setAttribute('aria-expanded', String(open));
      btn.textContent = open ? btn.dataset.hide : btn.dataset.show;
    };
    set(false);
    btn.hidden = false;
    btn.addEventListener('click', () => set(btn.getAttribute('aria-expanded') !== 'true'));
  });
})();
