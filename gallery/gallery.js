(() => {
  const exhibition = document.querySelector('#exhibition');
  const viewer = document.querySelector('.photo-viewer');
  if (!exhibition || !viewer || typeof viewer.showModal !== 'function') return;

  const room = exhibition.querySelector('.exhibit-room');
  const wall = room.querySelector('.wall-works');
  const frameTemplate = wall.querySelector('.main-work');
  const works = Array.from(document.querySelectorAll('#photos figure.gallery-photo'), (figure) => {
    const link = figure.querySelector('.photo-link');
    const thumbnail = link.querySelector('img');
    const frame = frameTemplate.cloneNode(true);
    frame.className = 'wall-work';
    frame.hidden = true;
    const image = frame.querySelector('img');
    image.alt = thumbnail.alt;
    image.height = Number(thumbnail.getAttribute('height'));
    image.width = Number(thumbnail.getAttribute('width'));
    image.draggable = false;
    frame.style.setProperty('--art-ratio', image.width / image.height);
    return {
      figure, link, frame, image, preview: thumbnail.src, original: link.href,
      number: figure.querySelector('.photo-index').textContent.trim(),
      title: figure.querySelector('.photo-title').textContent.trim()
    };
  });
  if (!works.length) return;
  wall.replaceChildren(...works.map(work => work.frame));

  const wallNumber = exhibition.querySelector('.wall-number');
  const wallTitle = exhibition.querySelector('.wall-title');
  const wallStatus = exhibition.querySelector('.wall-status');
  const enlarge = exhibition.querySelector('.wall-enlarge');
  const lamps = [...exhibition.querySelectorAll('[data-lamp]')];
  const stage = viewer.querySelector('.viewer-stage');
  const viewerTitle = viewer.querySelector('.viewer-title');
  const viewerCount = viewer.querySelector('.viewer-count');
  const closeButton = viewer.querySelector('.viewer-close');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let selected = -1;
  let target = 0;
  let position = 0;
  let velocity = 0;
  let animation = 0;
  let lastTime = 0;
  let opener;
  let viewerRequest = 0;
  let viewerFade;
  const wrap = value => ((value % works.length) + works.length) % works.length;

  function warmOriginal(work) {
    if (work.loadingOriginal) return work.loadingOriginal;
    const image = new Image();
    image.src = work.original;
    work.loadingOriginal = image.decode().then(() => {
      work.originalReady = true;
      if (work === works[selected]) {
        work.image.src = work.original;
        const shown = stage.querySelector('.viewer-image');
        if (viewer.open && shown?.dataset.work === work.number) shown.src = work.original;
      }
    }).catch(() => { work.loadingOriginal = null; });
    return work.loadingOriginal;
  }

  // Every picture owns its frame. Relative distance determines both its wall position
  // and its size, including at the seam between the last and first pictures.
  function paint(value) {
    position = value;
    works.forEach((work, index) => {
      const offset = wrap(index - position + works.length / 2) - works.length / 2;
      const distance = Math.abs(offset);
      if (distance >= 2) {
        if (!work.frame.hidden) work.frame.hidden = true;
        return;
      }
      if (!work.image.hasAttribute('src')) work.image.src = work.originalReady ? work.original : work.preview;
      const t = Math.max(0, 1 - distance);
      work.frame.style.setProperty('--offset', offset.toFixed(5));
      work.frame.style.setProperty('--emphasis', (t * t * (3 - 2 * t)).toFixed(5));
      work.frame.hidden = false;
    });
  }

  function stopMotion() {
    cancelAnimationFrame(animation);
    animation = 0;
    velocity = 0;
  }

  function settle(immediate = false) {
    if (immediate || reducedMotion.matches || Math.abs(position - target) < .0001 && Math.abs(velocity) < .01) {
      stopMotion();
      paint(target);
      return;
    }
    if (animation) return;
    lastTime = performance.now();
    animation = requestAnimationFrame(tick);
  }

  // An exact critically damped spring keeps both position and speed continuous when
  // a second arrow press changes the destination before the first step has finished.
  function tick(now) {
    const dt = Math.max(0, (now - lastTime) / 1000);
    lastTime = now;
    const distance = position - target;
    const omega = 7.5;
    const slope = velocity + omega * distance;
    const decay = Math.exp(-omega * dt);
    const remainder = (distance + slope * dt) * decay;
    velocity = (velocity - omega * slope * dt) * decay;
    if (Math.abs(remainder) < .0006 && Math.abs(velocity) < .012) {
      animation = 0;
      velocity = 0;
      paint(target);
      return;
    }
    paint(target + remainder);
    animation = requestAnimationFrame(tick);
  }

  function labelFrames() {
    works.forEach((work, index) => {
      const isMain = index === selected;
      const isPrevious = index === wrap(selected - 1);
      const isNext = index === wrap(selected + 1);
      const active = isMain || isPrevious || isNext;
      work.frame.classList.toggle('main-work', isMain);
      work.frame.classList.toggle('previous-work', isPrevious);
      work.frame.classList.toggle('next-work', isNext);
      work.frame.classList.toggle('side-work', !isMain && active);
      work.frame.tabIndex = active ? 0 : -1;
      if (isMain) work.frame.setAttribute('aria-haspopup', 'dialog');
      else work.frame.removeAttribute('aria-haspopup');
      if (active) {
        work.frame.removeAttribute('aria-hidden');
        const name = isMain ? `${work.number}번 ${work.title} 크게 보기`
          : `${isPrevious ? '이전' : '다음'} 작품, ${work.number}번 ${work.title}`;
        work.frame.setAttribute('aria-label', name);
      } else {
        work.frame.setAttribute('aria-hidden', 'true');
      }
    });
  }

  function select(value, { instant = false, announce = true } = {}) {
    cancelWallSwipe();
    const direction = Math.sign(value - target);
    target = value;
    const index = wrap(value);
    if (index !== selected) {
      const followFocus = wall.contains(document.activeElement);
      if (selected >= 0) {
        works[selected].figure.classList.remove('is-selected');
        works[selected].link.removeAttribute('aria-current');
      }
      selected = index;
      const work = works[index];
      work.figure.classList.add('is-selected');
      work.link.setAttribute('aria-current', 'true');
      labelFrames();
      wallNumber.textContent = `${work.number} / ${works.length}`;
      wallTitle.textContent = work.title;
      if (announce && !viewer.open) wallStatus.textContent = `${work.number}번, ${work.title}`;
      // Decode the immediate neighbors ahead of a step and have the next edge
      // previews ready as soon as a visitor starts dragging.
      for (const offset of [-2, -1, 0, 1, 2]) {
        const neighbor = works[wrap(index + offset)];
        if (!neighbor.image.hasAttribute('src')) neighbor.image.src = neighbor.preview;
      }
      if (work.originalReady && work.image.src !== work.original) work.image.src = work.original;
      warmOriginal(work).then(() => {
        if (selected !== index) return;
        warmOriginal(works[wrap(index - 1)]);
        warmOriginal(works[wrap(index + 1)]);
      });
      if (viewer.open) void changeViewer(work, direction);
      settle(instant || viewer.open);
      if (followFocus && !work.frame.hidden) work.frame.focus({ preventScroll: true });
    } else {
      settle(instant || viewer.open);
    }
  }

  function makeViewerImage(work) {
    const image = new Image();
    image.className = 'viewer-image';
    image.dataset.work = work.number;
    image.alt = work.image.alt;
    image.draggable = false;
    image.src = work.originalReady ? work.original : work.preview;
    return image;
  }

  function caption(work) {
    viewerCount.textContent = `${work.number} / ${works.length}`;
    viewerTitle.textContent = work.title;
  }

  async function changeViewer(work, direction) {
    const request = ++viewerRequest;
    const image = makeViewerImage(work);
    try {
      await image.decode();
    } catch {
      await warmOriginal(work);
      if (!work.originalReady) return;
      image.src = work.original;
      try { await image.decode(); } catch { return; }
    }
    if (work.originalReady && image.src !== work.original) {
      image.src = work.original;
      try { await image.decode(); } catch { return; }
    }
    if (viewerFade) await viewerFade;
    if (request !== viewerRequest || !viewer.open) return;
    const outgoing = stage.querySelector('.viewer-image');
    if (outgoing.dataset.work === work.number) return;
    caption(work);
    if (reducedMotion.matches || !image.animate) {
      stage.replaceChildren(image);
      return;
    }

    outgoing.className = 'viewer-departing';
    outgoing.alt = '';
    outgoing.setAttribute('aria-hidden', 'true');
    stage.append(image);
    const travel = direction * Math.min(32, stage.clientWidth * .045);
    const timing = { duration: 500, easing: 'cubic-bezier(.22,.65,.25,1)', fill: 'both' };
    const out = outgoing.animate([
      { opacity: 1, transform: 'none' },
      { opacity: 0, transform: `translateX(${-travel}px)` }
    ], timing);
    const incoming = image.animate([
      { opacity: 0, transform: `translateX(${travel}px)` },
      { opacity: 1, transform: 'none' }
    ], timing);
    viewerFade = Promise.allSettled([out.finished, incoming.finished]).then(() => {
      outgoing.remove();
      out.cancel();
      incoming.cancel();
      viewerFade = null;
    });
  }

  function openViewer(button) {
    opener = button;
    settle(true);
    const work = works[selected];
    stage.replaceChildren(makeViewerImage(work));
    caption(work);
    viewer.showModal();
    document.documentElement.classList.add('viewer-open');
    closeButton.focus();
  }

  works.forEach((work, index) => {
    work.link.setAttribute('aria-label', `${work.number}번 ${work.title} 전시실에서 보기`);
    work.link.addEventListener('click', event => {
      if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const distance = wrap(index - selected + works.length / 2) - works.length / 2;
      select(target + distance, { instant: Math.abs(distance) > 1 });
      work.frame.focus({ preventScroll: true });
      room.scrollIntoView({ block: 'center', inline: 'nearest' });
    });
    work.frame.addEventListener('click', () => {
      if (index === selected) openViewer(work.frame);
      else if (index === wrap(selected - 1)) select(target - 1);
      else if (index === wrap(selected + 1)) select(target + 1);
    });
  });

  enlarge.setAttribute('aria-haspopup', 'dialog');
  enlarge.addEventListener('click', () => openViewer(enlarge));
  closeButton.addEventListener('click', () => viewer.close());
  viewer.addEventListener('click', event => {
    if (event.target === viewer) viewer.close();
  });
  viewer.addEventListener('close', () => {
    if (viewer.open) return;
    ++viewerRequest;
    stage.getAnimations({ subtree: true }).forEach(effect => effect.cancel());
    document.documentElement.classList.remove('viewer-open');
    (opener === enlarge ? enlarge : works[selected].frame).focus({ preventScroll: true });
  });

  const previous = () => select(target - 1);
  const next = () => select(target + 1);
  exhibition.querySelector('.wall-prev').addEventListener('click', previous);
  exhibition.querySelector('.wall-next').addEventListener('click', next);
  viewer.querySelector('.previous-photo').addEventListener('click', previous);
  viewer.querySelector('.next-photo').addEventListener('click', next);

  function navigateWithKeys(event) {
    if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    select(target + (event.key === 'ArrowLeft' ? -1 : 1));
  }
  exhibition.addEventListener('keydown', navigateWithKeys);
  viewer.addEventListener('keydown', navigateWithKeys);
  reducedMotion.addEventListener('change', () => {
    if (reducedMotion.matches) {
      settle(true);
      stage.getAnimations({ subtree: true }).forEach(effect => effect.finish());
    }
  });

  function setLamp(value) {
    room.dataset.light = value;
    for (const lamp of lamps) lamp.setAttribute('aria-pressed', String(lamp.dataset.lamp === value));
  }
  for (const lamp of lamps) lamp.addEventListener('click', () => setLamp(lamp.dataset.lamp));

  // Capture only after horizontal intent is clear so taps, vertical scrolling, and
  // native pinch-to-zoom keep their normal behavior.
  function horizontalSwipe(surface, handlers) {
    let gesture;
    let suppressClick = false;
    function cancel() {
      if (!gesture) return;
      const { id, horizontal } = gesture;
      gesture = null;
      if (surface.hasPointerCapture(id)) surface.releasePointerCapture(id);
      surface.classList.remove('is-dragging');
      if (horizontal) handlers.cancel?.();
    }
    surface.addEventListener('pointerdown', event => {
      if (!event.isPrimary) { cancel(); return; }
      if (event.button !== 0 || (window.visualViewport?.scale || 1) > 1.01) return;
      suppressClick = false;
      gesture = { id: event.pointerId, x: event.clientX, y: event.clientY };
    });
    window.addEventListener('pointermove', event => {
      if (event.pointerId !== gesture?.id) return;
      const dx = event.clientX - gesture.x;
      const dy = event.clientY - gesture.y;
      if (!gesture.horizontal) {
        if (Math.max(Math.abs(dx), Math.abs(dy)) < 5) return;
        if (Math.abs(dy) >= Math.abs(dx)) { cancel(); return; }
        if (Math.abs(dx) < Math.abs(dy) * 1.25) return;
        gesture.horizontal = true;
        suppressClick = true;
        surface.setPointerCapture(event.pointerId);
        surface.classList.add('is-dragging');
        handlers.start?.();
      }
      handlers.move?.(dx);
      if (event.cancelable) event.preventDefault();
    }, { passive: false });
    window.addEventListener('pointerup', event => {
      if (event.pointerId !== gesture?.id) return;
      const { x, horizontal } = gesture;
      gesture = null;
      surface.classList.remove('is-dragging');
      if (horizontal) handlers.end(event.clientX - x);
    });
    window.addEventListener('pointercancel', event => {
      if (event.pointerId === gesture?.id) cancel();
    });
    surface.addEventListener('lostpointercapture', event => {
      if (gesture?.horizontal && event.pointerId === gesture.id && event.target === surface) cancel();
    });
    surface.addEventListener('click', event => {
      if (suppressClick && event.detail > 0) {
        suppressClick = false;
        event.preventDefault();
        event.stopImmediatePropagation();
      }
    }, true);
    return cancel;
  }

  let gripPosition = 0;
  let stride = 1;
  function draggedPosition(dx) {
    return gripPosition - Math.max(-1, Math.min(1, dx / stride));
  }
  const cancelWallSwipe = horizontalSwipe(room, {
    start() {
      stopMotion();
      gripPosition = position;
      const edgePercent = parseFloat(getComputedStyle(room).getPropertyValue('--edge-work'));
      stride = Math.max(1, wall.clientWidth * (.5 - edgePercent / 100));
    },
    move(dx) { if (!reducedMotion.matches) paint(draggedPosition(dx)); },
    end(dx) {
      if (Math.abs(dx) < Math.min(78, Math.max(38, stride * .22))) { settle(); return; }
      const nearest = Math.round(draggedPosition(dx));
      const destination = dx < 0
        ? Math.max(nearest, Math.floor(gripPosition + .001) + 1)
        : Math.min(nearest, Math.ceil(gripPosition - .001) - 1);
      select(destination);
    },
    cancel() { settle(); }
  });
  horizontalSwipe(stage, {
    end(dx) {
      if (Math.abs(dx) >= Math.min(72, Math.max(40, stage.clientWidth * .13))) select(target + (dx < 0 ? 1 : -1));
    }
  });

  setLamp(room.dataset.light || 'warm');
  select(0, { instant: true, announce: false });
  document.documentElement.classList.add('has-exhibition');
})();
