/* M-WAM page behaviour. No dependencies. three.js is only imported when the 3D lab scrolls near. */
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const small = matchMedia('(max-width: 700px)');
  const hasIO = 'IntersectionObserver' in window;
  /* AV1 copies (*.av1.mp4) are ~40% smaller at the same look; browsers without AV1 decode get the H.264 file. */
  const av1 = document.createElement('video').canPlayType('video/mp4; codecs="av01.0.05M.08"') === 'probably';
  const pick = src => src;   /* this build ships H.264 only */

  /* ── Hero: poster first, video after the page has loaded ── */
  const hero = $('.hero');
  const heroVideo = $('.hero-media video');
  requestAnimationFrame(() => hero && hero.classList.add('is-ready'));
  function startHero() {
    const saveData = navigator.connection && navigator.connection.saveData;
    if (!heroVideo || reduced || saveData) return;
    heroVideo.src = pick(small.matches ? heroVideo.dataset.srcMobile : heroVideo.dataset.src);
    heroVideo.addEventListener('playing', () => heroVideo.classList.add('is-on'), { once: true });
    heroVideo.play().catch(() => {});
  }
  if (document.readyState === 'complete') setTimeout(startHero, 200);
  else addEventListener('load', () => setTimeout(startHero, 200), { once: true });
  if (hasIO && heroVideo) new IntersectionObserver(([e]) => {
    if (!heroVideo.src) return;
    if (e.isIntersecting) heroVideo.play().catch(() => {}); else heroVideo.pause();
  }).observe(hero);

  /* ── Scroll: progress line, nav state, hero drift ── */
  const nav = $('.nav'), progress = $('.progress'), heroMedia = $('.hero-media');
  let ticking = false;
  function onScroll() {
    ticking = false;
    const y = scrollY, max = document.documentElement.scrollHeight - innerHeight;
    nav.classList.toggle('is-stuck', y > 24);
    progress.style.transform = 'scaleX(' + (max > 0 ? Math.min(1, y / max) : 0) + ')';
    if (heroMedia && !reduced && y < innerHeight * 1.2 && !matchMedia('(max-width: 900px)').matches) {
      const k = y / innerHeight;
      heroMedia.style.transform = 'translateY(calc(-54% + ' + (y * 0.18).toFixed(1) + 'px)) scale(' + (1 + k * 0.06).toFixed(4) + ')';
      heroMedia.style.opacity = Math.max(0, 1 - k * 1.1).toFixed(3);
    }
  }
  addEventListener('scroll', () => { if (!ticking) { ticking = true; requestAnimationFrame(onScroll); } }, { passive: true });
  onScroll();

  /* ── Mobile menu ── */
  const menuBtn = $('.menu-btn'), links = $('.nav-links');
  menuBtn.addEventListener('click', () => {
    const open = links.classList.toggle('is-open');
    menuBtn.setAttribute('aria-expanded', String(open));
    menuBtn.textContent = open ? 'Close' : 'Menu';
  });
  links.addEventListener('click', e => {
    if (e.target.closest('a')) { links.classList.remove('is-open'); menuBtn.setAttribute('aria-expanded', 'false'); menuBtn.textContent = 'Menu'; }
  });

  /* ── Reveal + count-up ── */
  function countUp(el) {
    const end = parseFloat(el.dataset.count), decimals = (el.dataset.count.split('.')[1] || '').length;
    const prefix = el.dataset.prefix || '', t0 = performance.now(), dur = 1300;
    (function frame(now) {
      const p = Math.min(1, (now - t0) / dur), eased = 1 - Math.pow(1 - p, 4);
      el.textContent = prefix + (end * eased).toFixed(decimals);
      if (p < 1) requestAnimationFrame(frame);
    })(t0);
  }
  if (hasIO && !reduced) {
    const io = new IntersectionObserver(entries => entries.forEach(e => {
      if (!e.isIntersecting) return;
      e.target.classList.add('in');
      $$('[data-count]', e.target).forEach(countUp);
      if (e.target.matches('[data-count]')) countUp(e.target);
      io.unobserve(e.target);
    }), { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
    $$('[data-r]').forEach(el => io.observe(el));
  } else {
    $$('[data-r]').forEach(el => el.classList.add('in'));
  }

  /* ── Active nav link ── */
  if (hasIO) {
    const byId = new Map($$('.nav-links a').map(a => [a.getAttribute('href').slice(1), a]));
    const spy = new IntersectionObserver(entries => entries.forEach(e => {
      if (!e.isIntersecting) return;
      byId.forEach(a => a.classList.remove('is-active'));
      const a = byId.get(e.target.id); if (a) a.classList.add('is-active');
    }), { rootMargin: '-45% 0px -50% 0px' });
    byId.forEach((_, id) => { const s = document.getElementById(id); if (s) spy.observe(s); });
  }

  /* ── Reel loops: fetched and played only while on screen ── */
  const saveData = navigator.connection && navigator.connection.saveData;
  if (hasIO && !reduced && !saveData) {
    const loopIO = new IntersectionObserver(entries => entries.forEach(e => {
      const v = e.target;
      if (e.isIntersecting) {
        if (!v.src) { v.src = pick(v.dataset.src); v.addEventListener('playing', () => v.classList.add('is-on'), { once: true }); }
        v.play().catch(() => {});
      } else if (v.src) v.pause();
    }), { threshold: 0.2 });
    $$('.loop video').forEach(v => loopIO.observe(v));
  }

  /* ── Task strip: each clip plays only while it is on screen ── */
  if (hasIO && !reduced && !(navigator.connection && navigator.connection.saveData)) {
    const tileIO = new IntersectionObserver(entries => entries.forEach(e => {
      const v = e.target;
      if (e.isIntersecting) {
        if (!v.src) { v.src = v.dataset.src; v.addEventListener('playing', () => v.classList.add('is-on'), { once: true }); }
        v.play().catch(() => {});
      } else if (v.src) v.pause();
    }), { rootMargin: '0px 25% 0px 25%', threshold: 0 });
    $$('.mq-tile video').forEach(v => tileIO.observe(v));
  }

  /* ── Task strip motion: it drifts on its own; a drag, swipe, wheel or key takes over,
     and the drift comes back after a few quiet seconds. The track holds the clips twice, so the
     position wraps by half its width without a visible jump. ── */
  const strip = $('.marquee'), track = strip && $('.mq-track', strip);
  if (strip && track) {
    const SPEED = 42, QUIET = 3500;               // px per second; ms of no input before the drift resumes
    let pos = strip.scrollLeft, last = 0, held = false, hover = false, resumeAt = 0, visible = true;
    const half = () => track.scrollWidth / 2;
    const wrap = x => { const h = half(); return h > 0 ? ((x % h) + h) % h : x; };
    const touch = () => { resumeAt = performance.now() + QUIET; };
    function tick(now) {
      const dt = last ? Math.min(0.05, (now - last) / 1000) : 0; last = now;
      if (!reduced && visible && !held && !hover && now > resumeAt) {
        pos = wrap(pos + SPEED * dt);
        strip.scrollLeft = pos;
      } else {
        pos = strip.scrollLeft;                     // follow whatever the reader did
        const h = half();                           // keep away from both ends so a swipe never hits a wall
        if (!reduced && !held && h > 0 && (pos < 2 || pos > h * 1.5)) { pos += pos < 2 ? h : -h; strip.scrollLeft = pos; }
      }
      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
    if (hasIO) new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(strip);
    strip.addEventListener('mouseenter', () => { hover = true; });
    strip.addEventListener('mouseleave', () => { hover = false; touch(); });
    ['wheel', 'touchstart', 'touchmove', 'keydown'].forEach(t => strip.addEventListener(t, touch, { passive: true }));
    strip.addEventListener('scroll', () => { if (performance.now() < resumeAt || held) touch(); }, { passive: true });
    // mouse drag (touch already scrolls natively)
    let x0 = 0, s0 = 0, moved = false;
    strip.addEventListener('pointerdown', e => {
      touch();
      if (e.pointerType !== 'mouse' || e.button !== 0) return;
      held = true; moved = false; x0 = e.clientX; s0 = strip.scrollLeft;
      strip.setPointerCapture(e.pointerId);
    });
    strip.addEventListener('pointermove', e => {
      if (!held) return;
      const dx = e.clientX - x0;
      if (Math.abs(dx) > 3) { moved = true; strip.classList.add('is-dragging'); }
      let x = s0 - dx;
      const h = half();
      if (x < 0) { x += h; s0 += h; } else if (x > h * 1.5) { x -= h; s0 -= h; }
      strip.scrollLeft = x;
    });
    const release = () => { if (!held) return; held = false; strip.classList.remove('is-dragging'); touch(); };
    strip.addEventListener('pointerup', release);
    strip.addEventListener('pointercancel', release);
    strip.addEventListener('click', e => { if (moved) { e.preventDefault(); e.stopPropagation(); moved = false; } }, true);
    strip.addEventListener('keydown', e => {
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        e.preventDefault();
        strip.scrollBy({ left: (e.key === 'ArrowRight' ? 1 : -1) * $('.mq-tile', strip).offsetWidth, behavior: reduced ? 'auto' : 'smooth' });
      }
    });
  }

  /* ── Idea scene: scroll position drives --p (pixels → points → trajectories) ── */
  const idea = $('.idea');
  function ideaProgress() {
    if (!idea) return;
    const r = idea.getBoundingClientRect(), span = r.height - innerHeight;
    const p = span > 0 ? Math.min(1, Math.max(0, -r.top / span) * 1.3) : 1;
    idea.style.setProperty('--p', reduced ? 1 : p.toFixed(4));
  }
  addEventListener('scroll', () => requestAnimationFrame(ideaProgress), { passive: true });
  addEventListener('resize', ideaProgress);
  ideaProgress();

  /* ── Film: one player, two scenes × two densities. Nothing is fetched until play. ── */
  const SCENES = { sim: { base: 'media/sim-', ar: '16 / 9', mobile: true }, real: { base: 'media/real-', ar: '2 / 1', mobile: false } };
  $$('.film').forEach(film => {
    const video = $('video', film), playBtn = $('.film-play', film), stage = $('.film-stage', film);
    const sceneBtns = $$('[data-scene]', film), modeBtns = $$('[data-film]', film);
    let scene = 'sim', mode = 'dense', primed = false;
    const variant = () => { const s = SCENES[scene]; return s.base + mode + (s.mobile && small.matches ? '-mobile' : ''); };
    function apply(keepTime) {
      const s = SCENES[scene];
      const t = keepTime ? video.currentTime : 0, wasPlaying = keepTime && !video.paused && !video.ended;
      stage.style.setProperty('--ar', s.mobile && small.matches ? '624 / 714' : s.ar);
      video.poster = variant() + '.webp';
      video.src = pick(variant() + '.mp4');
      if (keepTime && (t > 0 || wasPlaying)) {
        video.addEventListener('loadedmetadata', () => {
          video.currentTime = Math.min(t, video.duration || t);
          if (wasPlaying) video.play().catch(() => {});
        }, { once: true });
        video.load();
      }
      $$('[data-for]', film).forEach(el => { el.hidden = el.dataset.for !== scene; });
      $$('[data-sparse]', film).forEach(el => { el.hidden = mode !== 'sparse'; });
    }
    const prime = () => { if (!primed) { primed = true; apply(false); } };
    video.controls = false;
    video.removeAttribute('src'); video.replaceChildren();
    if (hasIO) {
      const near = new IntersectionObserver(([e]) => { if (e.isIntersecting) { near.disconnect(); prime(); } }, { rootMargin: '600px 0px' });
      near.observe(film);
    } else prime();
    small.addEventListener('change', () => { if (!primed) return; film.classList.remove('is-playing'); video.controls = false; apply(false); });
    modeBtns.forEach(b => b.addEventListener('click', () => {
      if (b.dataset.film === mode) return;
      mode = b.dataset.film; primed = true;
      modeBtns.forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      apply(true);
    }));
    sceneBtns.forEach(b => b.addEventListener('click', () => {
      if (b.dataset.scene === scene) return;
      scene = b.dataset.scene; primed = true;
      sceneBtns.forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      film.classList.remove('is-playing'); video.controls = false; video.pause();
      apply(false);
    }));
    playBtn.addEventListener('click', () => { prime(); video.controls = true; video.play().catch(() => {}); });
    video.addEventListener('play', () => film.classList.add('is-playing'));
    if (hasIO) new IntersectionObserver(([e]) => { if (!e.isIntersecting) video.pause(); }).observe(film);
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) $$('.film video').forEach(v => v.pause()); });

  /* ── 3D lab: import three.js and the scene only when it scrolls near ── */
  const lab = $('#motion-lab');
  if (lab) {
    let started = false;
    const load = () => {
      if (started) return; started = true;
      import('../robotwin-lab/view.js').then(m => m.mountLab(lab)).catch(error => {
        lab.dataset.ready = 'unavailable';
        const status = $('#lab-status'); status.hidden = false;
        status.textContent = 'Showing the preview. Reload to retry interactive 3D.';
        console.warn('3D viewer:', error);
      });
    };
    if (hasIO) {
      const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { io.disconnect(); load(); } }, { rootMargin: '500px 0px' });
      io.observe(lab);
    } else load();
  }

  /* ── Result tabs ── */
  const tabs = $$('[role="tab"]');
  function select(tab, focus) {
    tabs.forEach(t => {
      const on = t === tab;
      t.setAttribute('aria-selected', String(on)); t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute('aria-controls')).hidden = !on;
    });
    if (focus) tab.focus();
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => select(tab));
    tab.addEventListener('keydown', e => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (step) { e.preventDefault(); select(tabs[(i + step + tabs.length) % tabs.length], true); }
    });
  });
  if (tabs.length) select(tabs[0]);

  /* ── Figure lightbox ── */
  const box = $('#lightbox');
  if (box && box.showModal) {
    const img = $('img', box), title = $('p', box);
    $$('[data-zoom]').forEach(a => a.addEventListener('click', e => {
      e.preventDefault();
      img.src = a.dataset.zoom; img.alt = $('img', a).alt; title.textContent = a.dataset.title || '';
      box.showModal();
    }));
    box.addEventListener('click', e => { if (!e.target.closest('.lightbox-bar') || e.target.closest('button')) box.close(); });
  }

  /* ── Copy BibTeX ── */
  const copy = $('#copy-bib');
  if (copy && navigator.clipboard) {
    copy.hidden = false;
    copy.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText($('#bibtex').textContent); copy.firstChild.textContent = 'Copied'; }
      catch { copy.firstChild.textContent = 'Press Ctrl/Cmd+C'; }
      setTimeout(() => { copy.firstChild.textContent = 'Copy BibTeX'; }, 1800);
    });
  }
})();

/* ── Video in WeChat and other in-app browsers ─────────────────
   WeChat's browser refuses muted autoplay until its JS bridge is ready, and on Android it
   opens videos in its own full-screen player unless told otherwise. So: mark every video as
   inline, and once the bridge is ready (or on the reader's first touch) start the videos that
   are already loaded and on screen. Elsewhere this does nothing new. */
(function () {
  "use strict";
  var vids = function () { return [].slice.call(document.querySelectorAll("video")); };
  vids().forEach(function (v) {
    v.muted = true;
    v.setAttribute("playsinline", ""); v.setAttribute("webkit-playsinline", "");
    v.setAttribute("x5-playsinline", ""); v.setAttribute("x5-video-player-type", "h5-page");
  });
  function onScreen(el) {
    var r = el.getBoundingClientRect();
    return r.bottom > 0 && r.top < innerHeight && r.right > 0 && r.left < innerWidth && r.width > 0;
  }
  function kick() {
    vids().forEach(function (v) {
      if ((v.src || v.currentSrc) && v.paused && onScreen(v) && !v.hasAttribute("controls")) {
        v.addEventListener("playing", function () { v.classList.add("is-on"); }, { once: true });
        var p = v.play(); if (p && p.catch) p.catch(function () {});
      }
    });
  }
  var wx = /MicroMessenger/i.test(navigator.userAgent);
  if (wx) {
    var ready = function () {
      if (window.WeixinJSBridge && window.WeixinJSBridge.invoke) window.WeixinJSBridge.invoke("getNetworkType", {}, kick); else kick();
    };
    if (window.WeixinJSBridge) ready(); else document.addEventListener("WeixinJSBridgeReady", ready, false);
    var t = 0;
    window.addEventListener("scroll", function () { clearTimeout(t); t = setTimeout(kick, 120); }, { passive: true });
    setInterval(kick, 1500);   // clips that slide into view on their own (the task strip) are started too
  }
  // any browser that blocked autoplay: the first touch or click starts what is on screen
  var once = function () { kick(); document.removeEventListener("touchstart", once); document.removeEventListener("click", once); };
  document.addEventListener("touchstart", once, { passive: true });
  document.addEventListener("click", once);
})();
