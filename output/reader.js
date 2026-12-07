(() => {
  const dialog = document.createElement('dialog');
  if (typeof dialog.showModal !== 'function') return;

  dialog.className = 'output-reader';
  dialog.setAttribute('aria-labelledby', 'output-reader-title');
  dialog.innerHTML = `
    <header class="or-header">
      <h2 id="output-reader-title"></h2>
      <div class="or-tools">
        <button class="or-zoom" type="button" aria-pressed="false">확대</button>
        <button class="or-close" type="button" autofocus>닫기</button>
      </div>
    </header>
    <div class="or-stage">
      <div class="or-scroll" role="region" aria-label="전시 이미지" tabindex="0"><div class="or-sheet"></div></div>
      <div class="or-notice" hidden>
        <span class="or-notice-text" role="status"></span>
        <button class="or-retry" type="button" hidden>다시 불러오기</button>
      </div>
    </div>
    <div class="or-narration" hidden></div>
    <footer class="or-desk">
      <div class="or-current">
        <span class="or-position" aria-hidden="true"></span>
        <p class="or-caption" role="status"></p>
      </div>
      <div class="or-controls" role="group" aria-label="전시 지면 이동">
        <button class="or-prev" type="button" aria-label="이전 장"><i aria-hidden="true"></i></button>
        <select class="or-picker" aria-label="펼쳐 볼 지면"></select>
        <button class="or-flip" type="button" hidden></button>
        <button class="or-next" type="button" aria-label="다음 장"><i aria-hidden="true"></i></button>
      </div>
    </footer>`;
  document.body.append(dialog);

  const get = name => dialog.querySelector('.or-' + name);
  const title = dialog.querySelector('h2');
  const stage = get('stage');
  const scroll = get('scroll');
  const sheet = get('sheet');
  const caption = get('caption');
  const position = get('position');
  const previous = get('prev');
  const next = get('next');
  const picker = get('picker');
  const flip = get('flip');
  const notice = get('notice');
  const noticeText = get('notice-text');
  const retry = get('retry');
  const zoomButton = get('zoom');
  const narrationSlot = get('narration');
  const bookUrl = new URL('../history-book/content/book.json?v=4', document.baseURI);
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const images = new Map();
  let exhibit, opener, shownImage, loadingTimer, motion, gesture;
  let sequence = 0;
  let shownIndex = -1;
  let targetIndex = 0;
  let zoomed = false;

  function sizeImage() {
    if (!shownImage || !dialog.open) return;
    const padding = parseFloat(getComputedStyle(sheet).paddingLeft) * 2;
    const width = Math.max(1, scroll.clientWidth - padding);
    const {mode} = exhibit;
    const mountSpace = mode === 'banner' ? 28 : mode === 'calendar' ? 44 : 0;
    const height = Math.max(1, scroll.clientHeight - padding - mountSpace);
    const leafWidth = mode === 'notebook' || mode === 'book' ? width / 2 : mode === 'banner' ? width / 1.14 : width;
    const fit = Math.min(leafWidth, height * shownImage.naturalWidth / shownImage.naturalHeight);
    const enlarged = Math.max(fit * 1.8, Math.min(leafWidth, shownImage.naturalWidth));
    sheet.style.setProperty('--leaf-width', (zoomed ? enlarged : fit) + 'px');
  }

  function toggleZoom(value) {
    endGesture();
    motion?.stop();
    zoomed = value;
    dialog.classList.toggle('is-zoomed', zoomed);
    zoomButton.setAttribute('aria-pressed', String(zoomed));
    zoomButton.textContent = zoomed ? '화면 맞춤' : '확대';
    sizeImage();
    scroll.scrollTo(0, 0);
  }

  function imageFor(index) {
    if (!images.has(index)) {
      const print = exhibit.items[index];
      const image = new Image();
      image.alt = (print.printedPage ? print.printedPage + '쪽' : exhibit.heading) + ' · ' + print.name;
      image.draggable = false;
      image.src = print.url;
      images.set(index, image);
    }
    return images.get(index);
  }

  function visibleIndices(index) {
    if (exhibit.mode !== 'book' || index <= 0 || index === exhibit.items.length - 1) return [index];
    const left = index % 2 === 0 ? index - 1 : index;
    return [left, left + 1];
  }

  function showControls(index, indices) {
    const {items, mode} = exhibit;
    picker.value = String(index);
    previous.disabled = indices[0] === 0;
    next.disabled = indices.at(-1) === items.length - 1;
    if (mode === 'cards') {
      flip.textContent = index % 2 === 0 ? '뒷면 보기' : '앞면 보기';
    }
  }

  function captureSheet() {
    return [...sheet.querySelectorAll('img')].map(image => ({image, rect: image.getBoundingClientRect()}));
  }

  function commitImage(leaves, index, indices, turn, preview) {
    const departing = captureSheet();
    const oldIndex = shownIndex;
    const [image] = leaves;
    shownImage = image;
    shownIndex = index;
    const item = exhibit.items[index];
    if (item.spread || leaves.length === 2) {
      const spread = document.createElement('div');
      spread.className = 'or-spread';
      const second = leaves[1] ?? image.cloneNode();
      if (item.spread) second.alt = '';
      spread.append(image, second);
      sheet.replaceChildren(spread);
    } else if (exhibit.mode === 'banner' || exhibit.mode === 'calendar') {
      const mount = document.createElement('div');
      mount.className = exhibit.mode === 'banner' ? 'or-banner-display' : 'or-calendar-display';
      mount.append(image);
      if (exhibit.mode === 'banner') {
        const stand = document.createElement('div');
        stand.className = 'or-banner-stand';
        stand.setAttribute('aria-hidden', 'true');
        mount.append(stand);
      }
      sheet.replaceChildren(mount);
    } else {
      sheet.replaceChildren(image);
    }
    const {mode, items, interiorCount} = exhibit;
    if (mode === 'book') {
      const printed = indices.map(i => items[i].printedPage).filter(Boolean);
      position.textContent = printed.length ? printed.join('–') + ' / ' + interiorCount : '';
      window.bookNarration?.show(indices.map(i => i + 1), narrationSlot, items);
    } else if (mode !== 'banner') {
      position.textContent = (index + 1) + ' / ' + items.length;
    }
    caption.textContent = item.name;
    sizeImage();
    scroll.scrollTo(0, 0);
    zoomButton.disabled = false;
    if (!turn || !departing.length || visibleIndices(oldIndex)[0] === indices[0] || reducedMotion.matches || !window.animatePrintExhibit) {
      preview?.stop();
      return null;
    }
    if (preview?.active) {
      preview.play();
      return preview;
    }

    const sameCard = mode === 'cards' && Math.floor(oldIndex / 2) === Math.floor(index / 2);
    const effect = sameCard ? 'flip' : mode;
    return window.animatePrintExhibit(stage, departing, captureSheet(), Math.sign(index - oldIndex), effect);
  }

  async function showImage(index, turn = true, preview) {
    endGesture();
    targetIndex = index;
    const request = ++sequence;
    motion?.stop();
    motion = preview;
    clearTimeout(loadingTimer);
    notice.hidden = true;
    retry.hidden = true;
    const wasZoomed = zoomed;
    if (wasZoomed) toggleZoom(false);
    const indices = visibleIndices(index);
    if (exhibit.mode === 'book' && visibleIndices(shownIndex)[0] !== indices[0]) window.bookNarration?.stop();
    showControls(index, indices);
    scroll.setAttribute('aria-busy', 'true');
    loadingTimer = setTimeout(() => {
      noticeText.textContent = '이미지를 불러오는 중…';
      notice.hidden = false;
    }, 250);

    const leaves = indices.map(imageFor);
    try {
      await Promise.all(leaves.map(image => image.decode()));
      if (request !== sequence || !dialog.open) return;
      motion = commitImage(leaves, index, indices, turn && !wasZoomed, preview);
    } catch {
      if (request !== sequence || !dialog.open) return;
      preview?.stop();
      for (const i of indices) images.delete(i);
      noticeText.textContent = '이미지를 불러오지 못했습니다.';
      retry.hidden = false;
      return;
    } finally {
      if (request === sequence) {
        clearTimeout(loadingTimer);
        scroll.removeAttribute('aria-busy');
        notice.hidden = retry.hidden;
      }
    }

    // Keep the visible sheets and their neighboring views ready for the next turn.
    const nearby = new Set(indices);
    for (const adjacent of [indices[0] - 1, indices.at(-1) + 1]) {
      if (adjacent < 0 || adjacent >= exhibit.items.length) continue;
      for (const i of visibleIndices(adjacent)) {
        nearby.add(i);
        imageFor(i);
      }
    }
    for (const number of images.keys()) {
      if (!nearby.has(number)) images.delete(number);
    }
    if (motion) await motion.finished;
    if (request !== sequence || !dialog.open) return;
    motion = null;
  }

  async function loadExhibit() {
    const request = ++sequence;
    const group = exhibit;
    if (group.mode === 'book' && !group.items.length) {
      noticeText.textContent = '기록집을 불러오는 중…';
      notice.hidden = false;
      retry.hidden = true;
      try {
        const response = await fetch(bookUrl);
        if (!response.ok) throw new Error('Book manifest unavailable');
        const book = await response.json();
        group.items = book.pages.map(page => {
          const url = new URL(page.src, bookUrl);
          url.search = 'v=3';
          return {
            ...page, url: url.href, name: page.label,
            shortLabel: page.printedPage ? '본문 ' + page.printedPage + '쪽' : page.label,
            audio: page.audio ? new URL(page.audio, bookUrl).href : '',
          };
        });
        group.interiorCount = book.interiorCount;
      } catch {
        if (request !== sequence || !dialog.open) return;
        noticeText.textContent = '기록집을 불러오지 못했습니다.';
        retry.hidden = false;
        return;
      }
    }
    if (request !== sequence || !dialog.open) return;
    get('controls').hidden = group.items.length < 2;
    picker.hidden = group.items.length < 3;
    picker.replaceChildren(...group.items.map((item, i) => new Option(
      item.printedPage ? item.printedPage + '쪽 · ' + item.name : item.name, i,
    )));
    void showImage(0, false);
  }

  function open(trigger, nextExhibit) {
    opener = trigger;
    exhibit = nextExhibit;
    images.clear();
    shownImage = null;
    shownIndex = -1;
    targetIndex = 0;
    title.textContent = exhibit.heading;
    caption.textContent = '';
    position.textContent = '';
    sheet.replaceChildren();
    zoomButton.disabled = true;
    dialog.dataset.exhibit = exhibit.mode;
    get('controls').hidden = true;
    narrationSlot.hidden = exhibit.mode !== 'book';
    narrationSlot.replaceChildren();
    flip.hidden = exhibit.mode !== 'cards';
    dialog.showModal();
    document.documentElement.classList.add('has-output-reader');
    toggleZoom(false);
    void loadExhibit();
  }

  for (const section of document.querySelectorAll('[data-exhibit]')) {
    const trigger = section.querySelector('.artifact-card');
    const pages = section.querySelector('.exhibit-pages')?.content.querySelectorAll('a') ?? [];
    const group = {
      heading: trigger.querySelector('h2').textContent,
      mode: section.dataset.exhibit,
      items: [...pages].map(link => ({
        name: link.textContent, spread: link.hasAttribute('data-spread'),
        url: new URL(link.getAttribute('href'), document.baseURI).href,
      })),
    };
    trigger.setAttribute('aria-haspopup', 'dialog');
    trigger.addEventListener('click', event => {
      if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.altKey || event.ctrlKey || event.shiftKey) return;
      event.preventDefault();
      open(trigger, group);
    });
  }

  function move(direction, preview) {
    const indices = visibleIndices(targetIndex);
    const index = (direction > 0 ? indices.at(-1) : indices[0]) + direction;
    if (index >= 0 && index < exhibit.items.length) void showImage(index, true, preview);
  }

  previous.addEventListener('click', () => move(-1));
  next.addEventListener('click', () => move(1));
  flip.addEventListener('click', () => move(targetIndex % 2 === 0 ? 1 : -1));
  picker.addEventListener('change', () => { void showImage(Number(picker.value)); });
  zoomButton.addEventListener('click', () => toggleZoom(!zoomed));
  retry.addEventListener('click', () => {
    if (exhibit.items.length) void showImage(targetIndex);
    else void loadExhibit();
  });

  dialog.addEventListener('keydown', event => {
    if (event.target instanceof HTMLSelectElement || event.altKey || event.ctrlKey || event.metaKey || (zoomed && event.target === scroll)) return;
    const calendar = exhibit.mode === 'calendar';
    if (event.key === 'ArrowRight' || (calendar && event.key === 'ArrowDown')) {
      event.preventDefault();
      move(1);
    } else if (event.key === 'ArrowLeft' || (calendar && event.key === 'ArrowUp')) {
      event.preventDefault();
      move(-1);
    }
  });

  function endGesture(keepPreview = false) {
    if (!keepPreview) gesture?.preview?.stop();
    gesture = null;
    scroll.classList.remove('is-dragging');
    sheet.style.removeProperty('--pull-x');
  }

  function previewCalendar(distance) {
    const direction = Math.sign(-distance);
    if (direction !== gesture.direction) {
      gesture.preview?.stop();
      gesture.preview = null;
      gesture.direction = direction;
    }
    const index = shownIndex + direction;
    if (!direction || shownIndex !== targetIndex || !exhibit.items[index]) return;
    const before = captureSheet()[0];
    const image = imageFor(index);
    if (!before || !image.complete || !image.naturalWidth) return;
    gesture.preview ??= window.animatePrintExhibit?.(stage, [before], [{image, rect: before.rect}], direction, 'calendar', true);
    gesture.preview?.scrub(Math.min(.85, Math.abs(distance) / before.rect.height));
  }

  function displacement(event) {
    const x = event.clientX - gesture.x;
    const y = event.clientY - gesture.y;
    return gesture.vertical ? [y, x] : [x, y];
  }

  scroll.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0 || zoomed || shownIndex < 0 || exhibit.items.length < 2) return;
    gesture = {id: event.pointerId, x: event.clientX, y: event.clientY, vertical: exhibit.mode === 'calendar', moved: false};
  });
  scroll.addEventListener('pointermove', event => {
    if (event.pointerId !== gesture?.id) return;
    const [distance, cross] = displacement(event);
    if (!gesture.moved) {
      if (Math.abs(cross) > 8 && Math.abs(cross) > Math.abs(distance)) { endGesture(); return; }
      if (Math.abs(distance) < 8) return;
      gesture.moved = true;
      scroll.setPointerCapture(gesture.id);
      scroll.classList.add('is-dragging');
      motion?.stop();
    }
    if (!reducedMotion.matches) {
      if (gesture.vertical) {
        previewCalendar(distance);
      } else {
        const offset = Math.max(-36, Math.min(36, distance * .24));
        sheet.style.setProperty('--pull-x', offset + 'px');
      }
    }
  });
  scroll.addEventListener('pointerup', event => {
    if (event.pointerId !== gesture?.id) return;
    const [distance, cross] = displacement(event);
    const moved = gesture.moved;
    const turn = moved && Math.abs(distance) > 45 && Math.abs(distance) > Math.abs(cross) * 1.3;
    const direction = distance < 0 ? 1 : -1;
    const preview = gesture.direction === direction ? gesture.preview : null;
    endGesture(Boolean(preview));
    if (turn) {
      move(direction, preview);
    } else if (preview?.active) {
      motion = preview;
      preview.play(0);
    }
  });
  scroll.addEventListener('pointercancel', () => endGesture());
  scroll.addEventListener('lostpointercapture', event => {
    if (event.target === scroll && event.pointerId === gesture?.id) endGesture();
  });
  scroll.addEventListener('pointerleave', () => { if (!gesture?.moved) endGesture(); });

  get('close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', () => {
    if (dialog.open) return;
    ++sequence;
    motion?.stop();
    endGesture();
    window.bookNarration?.stop();
    clearTimeout(loadingTimer);
    document.documentElement.classList.remove('has-output-reader');
    opener.focus({preventScroll: true});
  });
  dialog.addEventListener('click', event => {
    if (event.target !== dialog) return;
    const bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
  });

  reducedMotion.addEventListener('change', () => { endGesture(); motion?.stop(); });
  window.addEventListener('resize', () => { endGesture(); motion?.stop(); sizeImage(); });
  if (typeof ResizeObserver === 'function') new ResizeObserver(sizeImage).observe(scroll);
})();
