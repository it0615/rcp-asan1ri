'use strict';

window.animatePrintExhibit = function animatePrintExhibit(stage, previous, next, direction, effect, interactive = false) {
  const stageRect = stage.getBoundingClientRect();
  const before = previous[0];
  const after = next[0];
  const layer = document.createElement('div');
  layer.className = 'or-motion';
  layer.setAttribute('aria-hidden', 'true');
  stage.append(layer);

  let frame, finish;
  const animations = [];
  const finished = new Promise(resolve => { finish = resolve; });
  function stop() {
    if (!layer.isConnected) return;
    cancelAnimationFrame(frame);
    layer.remove();
    stage.classList.remove('is-turning-spread', 'is-turning-bound');
    animations.forEach(animation => animation.cancel());
    for (const {image} of next) image.style.visibility = '';
    const canvas = layer.querySelector('canvas');
    if (canvas) canvas.width = canvas.height = 0;
    finish();
  }

  function overlay({image, rect}) {
    const copy = image.cloneNode();
    Object.assign(copy.style, {
      left: rect.left - stageRect.left + 'px',
      top: rect.top - stageRect.top + 'px',
      width: rect.width + 'px',
      height: rect.height + 'px',
      visibility: 'visible',
    });
    layer.append(copy);
    return copy;
  }

  function run(element, keyframes, duration, delay = 0, easing = 'ease-in-out') {
    animations.push(element.animate(keyframes, {duration, delay, fill: 'both', easing}));
  }

  if (['book', 'calendar', 'notebook'].includes(effect) && window.createPaperCurl) {
    const calendar = effect === 'calendar';
    const spread = previous.length === 2 || next.length === 2;
    const forward = direction > 0;
    const departing = forward ? previous.at(-1) : previous[0];
    const arriving = forward ? next[0] : next.at(-1);
    const moving = spread || forward ? departing : arriving;
    const start = moving.rect;
    const end = spread ? arriving.rect : start;
    const canvas = document.createElement('canvas');
    const scale = Math.min(window.devicePixelRatio || 1, 1.5, Math.sqrt(2400000 / (stageRect.width * stageRect.height)));
    canvas.width = Math.max(1, Math.round(stageRect.width * scale));
    canvas.height = Math.max(1, Math.round(stageRect.height * scale));
    const paint = window.createPaperCurl(canvas, moving.image, spread ? arriving.image : null, calendar);
    if (paint) {
      const curlDirection = spread ? direction : 1;
      const startX = (curlDirection > 0 ? start.left : start.right) - stageRect.left;
      const endX = (curlDirection > 0 ? end.right : end.left) - stageRect.left;
      const restBefore = spread && previous.find(entry => entry !== departing);
      const restAfter = spread && next.find(entry => entry !== arriving);
      if (!spread) overlay(forward ? arriving : departing);
      const resting = [
        restBefore && {element: overlay(restBefore), side: -direction},
        restAfter && {element: overlay(restAfter), side: direction},
      ].filter(Boolean);
      stage.classList.add(spread ? 'is-turning-spread' : 'is-turning-bound');
      if (!calendar && !spread) canvas.style.clipPath = 'inset(0 0 0 ' + Math.max(0, startX) + 'px)';
      layer.append(canvas);
      const duration = calendar ? 850 : spread ? 780 : 680;
      let progress = 0;
      function scrub(value) {
        if (!layer.isConnected) return;
        progress = value;
        const phase = spread || forward ? progress : 1 - progress;
        try {
          if (calendar) {
            const hingeY = start.top - stageRect.top;
            const clearance = Math.min(hingeY, start.height * .23);
            const spaceAboveBinding = Math.sin(Math.PI * phase) * clearance;
            canvas.style.clipPath = 'inset(' + (hingeY - spaceAboveBinding) + 'px 0 0)';
            paint({width: stageRect.height, height: stageRect.width, hingeX: hingeY,
              top: stageRect.right - start.right, pageWidth: start.height, pageHeight: start.width,
              direction: 1, progress: phase, single: false});
            return;
          }
          const hingeX = spread ? startX + (endX - startX) * progress : startX;
          const top = start.top - stageRect.top + (end.top - start.top) * progress;
          const pageWidth = start.width + (end.width - start.width) * progress;
          const pageHeight = start.height + (end.height - start.height) * progress;
          for (const {element, side} of resting) {
            element.style.left = (side < 0 ? hingeX - pageWidth : hingeX) + 'px';
            element.style.top = top + 'px';
            element.style.width = pageWidth + 'px';
            element.style.height = pageHeight + 'px';
          }
          paint({width: stageRect.width, height: stageRect.height, hingeX, top, pageWidth, pageHeight,
            direction: curlDirection, progress: phase, single: !spread});
        } catch {
          stop();
        }
      }
      function play(target = 1) {
        cancelAnimationFrame(frame);
        const initial = progress;
        const started = performance.now();
        const time = Math.max(140, duration * Math.abs(target - initial));
        function draw(now) {
          if (!layer.isConnected) return;
          const fraction = Math.max(0, (now - started) / time);
          if (fraction >= 1) { stop(); return; }
          const eased = fraction * fraction * (3 - 2 * fraction);
          scrub(initial + (target - initial) * eased);
          if (layer.isConnected) frame = requestAnimationFrame(draw);
        }
        draw(started);
      }
      if (interactive) scrub(0);
      else play();
      return {finished, stop, scrub, play, get active() { return layer.isConnected; }};
    }
  }

  if (interactive || !after.image.animate) {
    stop();
    return null;
  }
  const sameSize = Math.abs(before.rect.width - after.rect.width) < 3 && Math.abs(before.rect.height - after.rect.height) < 3;
  if (effect === 'flip' && sameSize) {
    after.image.style.visibility = 'hidden';
    const flat = 'perspective(1200px) rotateY(0deg)';
    const outgoing = 'perspective(1200px) rotateY(' + direction * -90 + 'deg)';
    const incoming = 'perspective(1200px) rotateY(' + direction * 90 + 'deg)';
    run(overlay(before), [
      {transform: flat, opacity: 1}, {transform: outgoing, opacity: .75},
    ], 280);
    const face = overlay(after);
    run(face, [
      {transform: incoming, opacity: .75}, {transform: flat, opacity: 1},
    ], 290, 280);
  } else {
    run(overlay(before), [
      {transform: 'none', opacity: 1},
      {transform: 'translateX(' + -direction * 26 + 'px)', opacity: 0},
    ], 520);
    run(after.image, [
      {transform: 'translateX(' + direction * 24 + 'px)', opacity: .35},
      {transform: 'none', opacity: 1},
    ], 520);
  }
  void Promise.allSettled(animations.map(animation => animation.finished)).then(stop);
  return {finished, stop};
};
