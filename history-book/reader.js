'use strict';

const get = (id) => document.getElementById(id);
const narration = window.bookNarration;
if (new URLSearchParams(location.search).get('from') === 'output') {
  const home = document.querySelector('.home');
  home.href = '../output/#record-book';
  home.setAttribute('aria-label', '산출물 전시로 돌아가기');
  home.querySelector('span').textContent = '산출물 전시';
}
const manifestUrl = new URL('content/book.json?v=4', document.baseURI);
const wide = window.matchMedia('(min-width: 721px)');
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const stage = get('stage');
const sheets = get('sheets');
const contents = get('contents');
const enlarged = get('enlarged');
const pageSelect = get('page-select');
const chatPanel = get('reader-chat');
const chatFrame = get('reader-chat-frame');
const chatToggle = get('toggle-reader-chat');
const closeChat = get('close-reader-chat');
const dockedChat = window.matchMedia('(min-width: 1000px)');
let desktopChatOpen = true;
let pages = [];
let interiorCount = 0;
let chapters = [];
let current = 1;
let facing = false;
let detailPage = 1;
let manualLayout = false;
let swipeStart;
let swipeFinished = -Infinity;
let finishTurn;

function pageFromAddress() {
  const value = new URLSearchParams(location.hash.slice(1)).get('page');
  return value && /^\d+$/.test(value) ? Math.max(1, Math.min(pages.length, Number(value))) : 1;
}

// The outside covers each occupy a view of their own.
function visiblePages() {
  if (!facing || current === 1 || current === pages.length) return [current];
  const left = current - current % 2;
  return left + 1 < pages.length ? [left, left + 1] : [left];
}

function resizeLeaves() {
  finishTurn?.();
  if (!pages.length) return;
  const room = stage.getBoundingClientRect();
  const inset = room.width >= 721 ? 32 : 12;
  const width = Math.min((room.width - 2 * inset) / visiblePages().length, (room.height - 2 * inset) * 148 / 210);
  sheets.style.setProperty('--leaf-width', Math.max(1, width) + 'px');
}

function resizeDetail() {
  if (!enlarged.open) return;
  const panel = get('magnifier');
  const img = get('detail-image');
  const ratio = img.naturalWidth ? img.naturalWidth / img.naturalHeight : 148 / 210;
  const fit = Math.min(panel.clientWidth - 32, (panel.clientHeight - 32) * ratio);
  panel.style.setProperty('--magnified-width', Math.max(1, fit * Number(get('zoom').value)) + 'px');
}

function pageTitle(page) {
  return page.printedPage ? page.printedPage + '쪽 · ' + page.label : page.label;
}

function openDetail(number) {
  finishTurn?.();
  detailPage = number;
  const page = pages[number - 1];
  get('detail-title').textContent = pageTitle(page);
  get('detail-image').src = page.src;
  get('detail-image').alt = page.label;
  get('zoom').value = '1';
  const transcript = get('transcript');
  transcript.open = false;
  transcript.hidden = !page.text;
  transcript.querySelector('p').textContent = page.text || '';
  enlarged.showModal();
  narration.show([number], get('detail-narration'), pages);
  resizeDetail();
  get('magnifier').scrollTo(0, 0);
}

function measureLeaves() {
  return Array.from(sheets.children, leaf => ({
    leaf, image: leaf.firstElementChild, rect: leaf.getBoundingClientRect(),
  }));
}

function animateTurn(previous, next, forward) {
  const spread = previous.length === 2 || next.length === 2;
  const departing = forward ? previous.at(-1) : previous[0];
  const arriving = forward ? next[0] : next.at(-1);
  const moving = spread || forward ? departing : arriving;
  const area = stage.getBoundingClientRect();
  const canvas = document.createElement('canvas');
  canvas.className = 'paper-curl';
  // A high-DPI tablet still needs only one temporary drawing surface per turn.
  const density = Math.min(window.devicePixelRatio || 1, 1.5, Math.sqrt(2400000 / (area.width * area.height)));
  canvas.width = Math.max(1, Math.round(area.width * density));
  canvas.height = Math.max(1, Math.round(area.height * density));
  const paint = window.createPaperCurl(canvas, moving.image, spread ? arriving.image : null);
  if (!paint) return;

  const overlay = document.createElement('div');
  overlay.className = 'paper-turn';
  overlay.setAttribute('aria-hidden', 'true');
  overlay.inert = true;
  const direction = spread && !forward ? -1 : 1;
  const start = moving.rect;
  const end = spread ? arriving.rect : start;
  const startX = (direction === 1 ? start.left : start.right) - area.left;
  const endX = spread ? (direction === 1 ? end.right : end.left) - area.left : startX;
  const startY = start.top - area.top;
  const endY = end.top - area.top;
  const resting = [];

  function addRestingLeaf(entry, side) {
    if (!entry) return;
    const box = document.createElement('div');
    box.className = 'resting-leaf';
    box.append(entry.image);
    overlay.append(box);
    resting.push({entry, box, side});
  }

  if (spread) {
    // The old page on the landing side stays underneath the back of the turning sheet.
    addRestingLeaf(previous.find(entry => entry !== departing), -direction);
    addRestingLeaf(next.find(entry => entry !== arriving), direction);
  } else {
    addRestingLeaf(forward ? arriving : departing, 1);
    // Only the bound side is clipped; the lifted corners can rise above the top margin.
    canvas.style.clipPath = 'inset(0 0 0 ' + Math.max(0, startX) + 'px)';
  }
  overlay.append(canvas);
  stage.append(overlay);
  sheets.classList.add('turn-in-progress');

  const duration = spread ? 780 : 680;
  let frame;
  const draw = (t) => {
    const p = t * t * (3 - 2 * t);
    const hingeX = startX + (endX - startX) * p;
    const top = startY + (endY - startY) * p;
    const pageWidth = start.width + (end.width - start.width) * p;
    const pageHeight = start.height + (end.height - start.height) * p;
    for (const {box, side} of resting) {
      box.style.width = pageWidth + 'px';
      box.style.height = pageHeight + 'px';
      box.style.transform = 'translate(' + (side > 0 ? hingeX : hingeX - pageWidth) + 'px,' + top + 'px)';
    }
    paint({width: area.width, height: area.height, hingeX, top, pageWidth, pageHeight,
      direction, progress: !spread && !forward ? 1 - p : p, single: !spread});
  };

  finishTurn = () => {
    cancelAnimationFrame(frame);
    for (const {entry} of resting) {
      if (sheets.contains(entry.leaf)) entry.leaf.prepend(entry.image);
    }
    overlay.remove();
    sheets.classList.remove('turn-in-progress');
    canvas.width = canvas.height = 0;
    finishTurn = undefined;
  };
  const started = performance.now();
  function tick(now) {
    const elapsed = (now - started) / duration;
    if (elapsed >= 1) {
      finishTurn();
      return;
    }
    try {
      draw(Math.max(0, elapsed));
      frame = requestAnimationFrame(tick);
    } catch (error) {
      // Keep the destination readable if the browser loses its drawing surface.
      finishTurn();
      console.warn('페이지 넘김 효과를 표시할 수 없습니다.', error);
    }
  }
  tick(started);
}

function render() {
  finishTurn?.();
  const visible = visiblePages();
  if (!enlarged.open) narration.show(visible, get('narration-home'), pages);
  sheets.classList.toggle('open', visible.length === 2);
  const leaves = visible.map((number) => {
    const page = pages[number - 1];
    const leaf = document.createElement('button');
    leaf.type = 'button';
    leaf.className = 'leaf';
    leaf.setAttribute('aria-label', pageTitle(page) + ', 확대 보기');
    leaf.setAttribute('aria-haspopup', 'dialog');
    const image = page.image;
    image.alt = '';
    image.draggable = false;
    leaf.append(image);
    leaf.addEventListener('click', () => {
      if (performance.now() - swipeFinished < 350) return;
      openDetail(number);
    });
    return leaf;
  });
  sheets.replaceChildren(...leaves);
  resizeLeaves();
  pageSelect.value = String(current);
  get('layout').setAttribute('aria-pressed', String(facing));
  const leavesOnScreen = visible.map(number => pages[number - 1]);
  const printed = leavesOnScreen.map(page => page.printedPage).filter(Boolean);
  get('current').textContent = printed.length ? printed.join('–') : leavesOnScreen.map(page => page.label).join(' · ');
  get('total').textContent = printed.length ? '/ ' + interiorCount + '쪽' : '';
  get('previous').disabled = visible[0] === 1;
  get('next').disabled = visible[visible.length - 1] === pages.length;
  const label = pages[current - 1].label;
  get('place').textContent = label;
  get('announcement').textContent = leavesOnScreen.map(pageTitle).join(', ');
  const active = chapters.filter(chapter => chapter.page <= current).at(-1);
  get('chapters').querySelectorAll('button').forEach(button => {
    button.setAttribute('aria-current', String(Number(button.value) === active?.page));
  });
}

function navigate(number, updateAddress = true) {
  finishTurn?.();
  const oldNumber = current;
  const previous = !reducedMotion.matches && window.createPaperCurl && sheets.childElementCount ? measureLeaves() : [];
  const oldSpread = visiblePages();
  current = Math.max(1, Math.min(pages.length, number));
  if (oldNumber !== current) narration.stop();
  if (updateAddress && current !== pageFromAddress()) {
    const url = new URL(location.href);
    url.hash = 'page=' + current;
    history.pushState(null, '', url);
  }
  render();
  if (previous.length && oldSpread[0] !== visiblePages()[0]) {
    animateTurn(previous, measureLeaves(), current > oldNumber);
  }
}

reducedMotion.addEventListener('change', () => finishTurn?.());

function turn(direction) {
  const visible = visiblePages();
  const edge = direction > 0 ? visible[visible.length - 1] : visible[0];
  if ((direction < 0 && edge === 1) || (direction > 0 && edge === pages.length)) return;
  navigate(edge + direction);
}

function buildNavigation() {
  pages.forEach((page, index) => {
    pageSelect.add(new Option(pageTitle(page), String(index + 1)));
  });
  const nav = get('chapters');
  chapters.forEach(chapter => {
    const button = document.createElement('button');
    button.type = 'button';
    button.value = chapter.page;
    const name = document.createElement('span');
    name.textContent = chapter.title;
    const number = document.createElement('small');
    const printedPage = pages[chapter.page - 1].printedPage;
    if (printedPage) number.textContent = printedPage + '쪽';
    button.append(name, number);
    button.addEventListener('click', () => {
      contents.close();
      navigate(chapter.page);
    });
    nav.append(button);
  });
  get('open-contents').disabled = !chapters.length;
}

function resizeReader() {
  const canShowSpread = stage.clientWidth >= 721;
  if (pages.length && !manualLayout && facing !== canShowSpread) {
    facing = canShowSpread;
    render();
  } else {
    resizeLeaves();
  }
}

function setChatOpen(open, moveFocus = true) {
  if (dockedChat.matches) desktopChatOpen = open;
  if (open) {
    // Reuse the frame so that closing the panel or turning pages keeps the conversation.
    if (!chatFrame.hasAttribute('src')) chatFrame.src = chatFrame.dataset.src;
    if (dockedChat.matches) chatPanel.open = true;
    else if (!chatPanel.open) {
      narration.stop();
      chatPanel.showModal();
    }
  } else if (chatPanel.open) {
    chatPanel.close();
  }
  chatToggle.setAttribute('aria-expanded', String(open));
  chatToggle.setAttribute('aria-label', open ? '마을 챗봇 닫기' : '마을 챗봇 열기');
  if (moveFocus) (open ? closeChat : chatToggle).focus({preventScroll: true});
  resizeReader();
}

function arrangeChat() {
  const keepFocus = chatPanel.contains(document.activeElement);
  if (chatPanel.open) chatPanel.close();
  chatPanel.setAttribute('role', dockedChat.matches ? 'complementary' : 'dialog');
  if (dockedChat.matches) chatToggle.removeAttribute('aria-haspopup');
  else chatToggle.setAttribute('aria-haspopup', 'dialog');
  setChatOpen(keepFocus || (dockedChat.matches && desktopChatOpen), keepFocus);
}
chatToggle.addEventListener('click', () => setChatOpen(!chatPanel.open));
closeChat.addEventListener('click', () => setChatOpen(false));
chatPanel.addEventListener('cancel', event => {
  event.preventDefault();
  setChatOpen(false);
});
chatPanel.addEventListener('click', event => {
  if (dockedChat.matches || event.target !== chatPanel) return;
  const {left, right, top, bottom} = chatPanel.getBoundingClientRect();
  if (event.clientX < left || event.clientX > right || event.clientY < top || event.clientY > bottom) setChatOpen(false);
});
window.addEventListener('message', event => {
  if (event.origin === location.origin && event.source === chatFrame.contentWindow &&
      event.data?.type === 'rcp:chat:close' && chatPanel.open) setChatOpen(false);
});
dockedChat.addEventListener('change', arrangeChat);
arrangeChat();

get('previous').addEventListener('click', () => turn(-1));
get('next').addEventListener('click', () => turn(1));
get('enlarge').addEventListener('click', () => openDetail(current));
get('open-contents').addEventListener('click', () => {
  narration.stop();
  contents.showModal();
});
enlarged.addEventListener('close', () => {
  if (!enlarged.open) narration.show(visiblePages(), get('narration-home'), pages);
});
pageSelect.addEventListener('change', () => navigate(Number(pageSelect.value)));
get('layout').addEventListener('click', () => {
  manualLayout = true;
  facing = !facing;
  render();
});
window.addEventListener('hashchange', () => {
  if (pages.length) navigate(pageFromAddress(), false);
});
document.querySelectorAll('[data-close]').forEach(button => {
  button.addEventListener('click', () => button.closest('dialog').close());
});
[contents, enlarged].forEach(dialog => {
  dialog.addEventListener('click', event => {
    if (event.target !== dialog) return;
    const {left, right, top, bottom} = dialog.getBoundingClientRect();
    if (event.clientX < left || event.clientX > right || event.clientY < top || event.clientY > bottom) dialog.close();
  });
});
get('zoom').addEventListener('change', () => { resizeDetail(); get('magnifier').scrollTo(0, 0); });
get('detail-image').addEventListener('load', resizeDetail);
get('detail-image').addEventListener('error', () => {
  get('detail-image').alt = pages[detailPage - 1].label + ' · 이미지 로딩 실패';
});
window.addEventListener('resize', () => { resizeReader(); resizeDetail(); });
if (window.ResizeObserver) {
  new ResizeObserver(resizeReader).observe(stage);
  new ResizeObserver(resizeDetail).observe(get('magnifier'));
}

document.addEventListener('keydown', event => {
  if (chatPanel.open && (chatPanel.contains(event.target) || !dockedChat.matches)) {
    if (event.key === 'Escape') {
      event.preventDefault();
      setChatOpen(false);
    }
    return;
  }
  if (!pages.length || contents.open || enlarged.open || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
      event.target.closest('input, select, textarea, [contenteditable="true"]')) return;
  switch (event.key) {
    case 'ArrowRight': case 'PageDown': event.preventDefault(); turn(1); break;
    case 'ArrowLeft': case 'PageUp': event.preventDefault(); turn(-1); break;
    case 'Home': event.preventDefault(); navigate(1); break;
    case 'End': event.preventDefault(); navigate(pages.length); break;
  }
});

stage.addEventListener('pointerdown', event => {
  if (!event.isPrimary) { swipeStart = undefined; return; }
  if (event.pointerType === 'touch') swipeStart = {x: event.clientX, y: event.clientY};
});
stage.addEventListener('pointercancel', () => { swipeStart = undefined; });
stage.addEventListener('pointerup', event => {
  if (!swipeStart || !pages.length) return;
  const dx = event.clientX - swipeStart.x;
  const dy = event.clientY - swipeStart.y;
  swipeStart = undefined;
  if (Math.abs(dx) > 50 && Math.abs(dx) > 1.5 * Math.abs(dy)) {
    swipeFinished = performance.now();
    turn(dx < 0 ? 1 : -1);
  }
});

let pendingBook;
let preloadInProgress = false;

async function fetchBook() {
  const response = await fetch(manifestUrl);
  if (!response.ok) throw new Error('book.json ' + response.status);
  const book = await response.json();
  if (!Array.isArray(book.pages) || !book.pages.length ||
      book.pages.some(page => typeof page.src !== 'string' || !page.src.trim())) {
    throw new Error('기록집 페이지 정보가 올바르지 않습니다.');
  }
  return {...book, pages: book.pages.map(page => {
    const image = new URL(page.src, manifestUrl);
    image.search = 'v=3';
    return {
      ...page,
      src: image.href,
      audio: page.audio ? new URL(page.audio, manifestUrl).href : '',
      shortLabel: page.printedPage ? '본문 ' + page.printedPage + '쪽' : page.label,
    };
  })};
}

async function decodePage(page) {
  const image = new Image();
  image.decoding = 'async';
  image.alt = '';
  image.draggable = false;
  const url = new URL(page.src);
  // Revalidate only a failed resource. Keep successful pages across retries.
  if (page.failures) url.searchParams.set('retry', String(page.failures));
  if (typeof image.decode === 'function') {
    image.src = url.href;
    await image.decode();
  } else {
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = reject;
      image.src = url.href;
    });
  }
  if (!image.naturalWidth) throw new Error('이미지를 읽을 수 없습니다.');
  page.src = image.src;
  page.image = image;
}

async function preparePages(bookPages) {
  const total = bookPages.length;
  const progress = get('loading-progress');
  const pending = bookPages.filter(page => !page.image);
  let ready = total - pending.length;
  let next = 0;
  let announcedBucket = -1;
  function updateProgress() {
    const count = ready + ' / ' + total + '쪽 준비됨';
    progress.value = ready;
    get('loading-count').textContent = count;
    const bucket = Math.floor(ready * 4 / total);
    if (bucket !== announcedBucket) {
      get('loading-status').textContent = count;
      announcedBucket = bucket;
    }
  }
  progress.max = total;
  updateProgress();
  // Keep one reusable image per page. Let the browser manage its decoded surfaces.
  const lowMemory = navigator.deviceMemory <= 4 || !wide.matches;
  const workers = Math.min(pending.length, lowMemory ? 2 : 4);
  async function worker() {
    while (next < pending.length) {
      const page = pending[next++];
      try {
        await decodePage(page);
        ready++;
        updateProgress();
      } catch {
        page.failures = (page.failures || 0) + 1;
      }
    }
  }
  await Promise.all(Array.from({length: workers}, worker));
  return total - ready;
}

async function load() {
  if (preloadInProgress || pages.length) return;
  preloadInProgress = true;
  const retry = get('loading-retry');
  const retryHadFocus = document.activeElement === retry;
  retry.hidden = true;
  sheets.setAttribute('aria-busy', 'true');
  get('loading-title').textContent = '기록집을 준비하고 있습니다';
  try {
    pendingBook ??= await fetchBook();
    const missing = await preparePages(pendingBook.pages);
    if (missing) {
      const message = missing + '쪽을 불러오지 못했습니다. 다시 시도하면 남은 쪽을 이어서 불러옵니다.';
      get('loading-title').textContent = '기록집을 여는 데 시간이 더 필요합니다';
      get('loading-count').textContent = message;
      get('loading-status').textContent = message;
      retry.hidden = false;
      if (retryHadFocus) retry.focus();
      return;
    }
    // Assign only when every page is usable. Keyboard and hash handlers stay idle until then.
    pages = pendingBook.pages;
    interiorCount = pendingBook.interiorCount;
    chapters = pendingBook.chapters || [];
    if (chapters[0]?.page !== 1) chapters = [{page: 1, title: '앞표지'}, ...chapters];
    pendingBook = undefined;
    if (!manualLayout) facing = stage.clientWidth >= 721;
    buildNavigation();
    get('loading').hidden = true;
    get('controls').hidden = false;
    get('narration-home').hidden = false;
    navigate(pageFromAddress(), false);
    if (retryHadFocus) pageSelect.focus();
  } catch (error) {
    get('loading-title').textContent = '기록집을 불러오지 못했습니다';
    const message = '페이지 정보를 확인할 수 없습니다. 연결 상태를 확인한 뒤 다시 시도해 주세요.';
    get('loading-count').textContent = message;
    get('loading-status').textContent = message;
    retry.hidden = false;
    if (retryHadFocus) retry.focus();
    console.error(error);
  } finally {
    sheets.setAttribute('aria-busy', 'false');
    preloadInProgress = false;
  }
}
// Cached and current HTML both provide this placeholder while the script starts.
stage.removeAttribute('aria-busy');
get('loading').outerHTML = `<div class="loading-card" id="loading">
  <p id="loading-title">기록집을 준비하고 있습니다</p>
  <progress id="loading-progress" aria-label="기록집 페이지 준비 진행률"></progress>
  <p id="loading-count" aria-hidden="true">페이지 정보를 불러오는 중</p>
  <p id="loading-status" class="sr-only" role="status" aria-atomic="true">페이지 정보를 불러오는 중입니다.</p>
  <button class="tool" id="loading-retry" type="button" hidden>다시 시도</button>
</div>`;
get('loading-retry').addEventListener('click', load);
void load();
