const CHAT_API_URL = 'https://paiselab-5070ti.tailfa1e69.ts.net:8443/asan/api/chat';
const GUIDE_ORIGIN = 'https://paiselab-5070ti.tailfa1e69.ts.net:8443';
const CHARACTER_ASSETS = '../assets/characters/';
const embedded = new URLSearchParams(location.search).get('embed') === '1';
document.documentElement.classList.toggle('embedded', embedded);
// Requests from the RCP site cannot depend on a third-party session cookie.
const clientSession = location.origin === GUIDE_ORIGIN ? undefined : crypto.randomUUID();

const guides = {
  aru: {
    name: '아루', title: '아루와 대화', role: '마을의 옛 풍경을 살피는 기억지기',
    greeting: '안녕하세요, 아루예요.',
    introduction: '옛 사진을 펼치면 길부터 봐요. 지금도 남아 있는 길모퉁이를 발견하면 참 반가워요!',
    starters: ['여민루는 어떤 곳인가요?', '아산1리의 옛 풍경을 들려주세요.'],
  },
  daon: {
    name: '다온', title: '다온과 대화', role: '이웃의 일상에 귀 기울이는 이야기지기',
    greeting: '반가워요, 다온이에요!',
    introduction: '저는 ‘밥 먹고 가요’라는 말이 참 좋아요. 한마디에 이웃을 챙기는 따듯한 마음이 담겨 있잖아요~',
    starters: ['마을 주민의 기억을 어떻게 모았나요?', '기록집에는 어떤 이야기가 담겨 있나요?'],
  },
};

const messages = document.querySelector('#messages');
const form = document.querySelector('#chat');
const question = document.querySelector('#question');
const send = document.querySelector('#send');
const statusNode = document.querySelector('#status');
const retry = document.querySelector('#retry');
const directChat = document.querySelector('#direct-chat');
const starters = document.querySelector('#starters');
const transcript = document.querySelector('#transcript');
const portrait = document.querySelector('#portrait');
const typingIndicator = document.querySelector('.typing-indicator');
const thinkingAvatar = typingIndicator.querySelector('.thinking-avatar');
const typingLabel = typingIndicator.querySelector('.typing-label');
const radios = document.querySelectorAll('[name=persona]');
const conversations = new Map();
let persona = null;
let contextToken = null;
let activeRequest = null;

// The public village guide's response renderers support sourced cards and downloadable files.
const mapPath = /^\/asan\/maps\/[a-z0-9][a-z0-9_-]{0,79}\.png$/;
const imagePath = /^\/asan\/images\/[a-z0-9][a-z0-9_-]{0,79}\.(?:png|jpe?g|webp)$/;
const archivePath = /^\/asan\/archive\/e\/RCP-A-[a-f0-9]{8,64}$/;
const downloadTypes = new Map([
  ['json', 'application/json'], ['csv', 'text/csv'], ['txt', 'text/plain'], ['md', 'text/markdown'],
]);
const downloadName = /^[\p{L}\p{N}][\p{L}\p{N}._ -]{0,95}$/u;

function openLink(url, label) {
  const link = document.createElement('a');
  link.href = url;
  link.textContent = label;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  link.setAttribute('aria-label', `${label} (새 탭)`);
  return link;
}

function cardLinkUrl(value) {
  if (typeof value !== 'string') return null;
  if (mapPath.test(value) || imagePath.test(value) || archivePath.test(value)) return new URL(value, GUIDE_ORIGIN).href;
  try {
    const url = new URL(value);
    if (url.protocol === 'https:' && !url.username && !url.password) return url.href;
  } catch {
    return null;
  }
  return null;
}

function appendCitations(container, sources, label, shown) {
  if (!Array.isArray(sources)) return;
  const list = document.createElement('ul');
  if (label) {
    list.className = 'guide-item-sources';
    list.setAttribute('aria-label', label);
  }
  for (const source of sources) {
    const url = source?.url;
    const href = cardLinkUrl(url);
    if (!href || typeof source.title !== 'string' || !source.title.trim()) continue;
    const item = document.createElement('li');
    const title = source.publisher ? source.publisher + ' · ' + source.title : source.title;
    item.append(openLink(href, title));
    list.append(item);
    if (source.id) shown?.add(source.id);
  }
  if (list.childElementCount) container.append(list);
}

function mapTargetLinks(content, entries) {
  const urls = new Set();
  if (!Array.isArray(entries)) return urls;
  const targets = document.createElement('ul');
  targets.className = 'guide-map-targets';
  targets.setAttribute('role', 'list');
  targets.setAttribute('aria-label', '장소별 지도');
  for (const entry of entries) {
    const href = cardLinkUrl(entry?.map_url);
    const label = typeof entry?.label === 'string' ? entry.label.trim() : '';
    if (!href || !label) continue;
    const item = document.createElement('li');
    item.append(openLink(href, `${label} 지도`));
    targets.append(item);
    urls.add(href);
  }
  if (targets.childElementCount) content.append(targets);
  return urls;
}

function mapSources(content, sources) {
  if (!Array.isArray(sources)) return;
  const list = document.createElement('ul');
  for (const source of sources) {
    const href = cardLinkUrl(source?.url);
    if (!href || typeof source.title !== 'string' || !source.title.trim()) continue;
    const label = source.publisher ? `${source.publisher} · ${source.title}` : source.title;
    const item = document.createElement('li');
    item.append(openLink(href, label));
    list.append(item);
  }
  if (!list.childElementCount) return;
  const details = document.createElement('details');
  details.className = 'guide-map-sources';
  const summary = document.createElement('summary');
  summary.textContent = '지도 위치 출처';
  details.append(summary, list);
  content.append(details);
}

function imageCard(card) {
  const url = card.image_url;
  const hasImage = typeof url === 'string' && (mapPath.test(url) || (card.type === 'image' && imagePath.test(url)));
  if (!hasImage && card.type !== 'map') return null;
  const content = document.createElement('div');
  if (hasImage) {
    const picture = document.createElement('img');
    picture.src = new URL(url, GUIDE_ORIGIN).href;
    picture.alt = typeof card.alt === 'string' && card.alt ? card.alt : card.title;
    picture.loading = 'lazy';
    picture.decoding = 'async';
    content.append(picture);
    if (typeof card.caption === 'string' && card.caption.trim()) {
      const caption = document.createElement('p');
      caption.className = 'guide-media-caption';
      caption.textContent = card.caption;
      content.append(caption);
    }
  }
  const targetUrls = card.type === 'map' ? mapTargetLinks(content, card.targets) : new Set();
  const links = document.createElement('div');
  links.className = 'guide-card-links';
  for (const entry of Array.isArray(card.links) ? card.links : []) {
    const href = cardLinkUrl(entry?.url);
    if (href && !targetUrls.has(href) && typeof entry.label === 'string' && entry.label.trim()) {
      links.append(openLink(href, entry.label));
    }
  }
  if (links.childElementCount) content.append(links);
  if (card.type === 'map') mapSources(content, card.sources);
  return content.childElementCount ? content : null;
}

function tableCard(card, shown) {
  const { columns, rows } = card;
  if (!Array.isArray(columns) || !columns.length || !columns.every(cell => typeof cell === 'string')
      || !Array.isArray(rows) || !rows.length || !rows.every(row => Array.isArray(row)
        && row.length === columns.length && row.every(cell => typeof cell === 'string'))) return null;

  const scroll = document.createElement('div');
  scroll.className = 'guide-card-scroll';
  scroll.tabIndex = 0;
  scroll.setAttribute('role', 'region');
  scroll.setAttribute('aria-label', `${card.title} 표`);
  const table = document.createElement('table');
  const head = table.createTHead().insertRow();
  for (const label of columns) {
    const heading = document.createElement('th');
    heading.scope = 'col';
    heading.textContent = label;
    head.append(heading);
  }
  const body = table.createTBody();
  for (const [index, row] of rows.entries()) {
    const line = body.insertRow();
    for (const value of row) line.insertCell().textContent = value;
    if (Array.isArray(card.row_sources)) {
      appendCitations(line.cells[line.cells.length - 1], card.row_sources[index], '이 행의 출처', shown);
    }
  }
  scroll.append(table);
  return scroll;
}

function listCard(card) {
  if (!Array.isArray(card.items) || !card.items.length || !card.items.every(item => typeof item === 'string')) {
    return null;
  }
  const list = document.createElement('ul');
  for (const text of card.items) {
    const item = document.createElement('li');
    item.textContent = text;
    list.append(item);
  }
  return list;
}

function downloadCard(card) {
  const mime = downloadTypes.get(card.format);
  if (!mime || typeof card.text !== 'string') return null;
  const suffix = `.${card.format}`;
  const filename = typeof card.filename === 'string' && downloadName.test(card.filename)
    && card.filename.toLowerCase().endsWith(suffix) ? card.filename : `asan1ri${suffix}`;
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'guide-card-download';
  button.textContent = `${card.format.toUpperCase()} 파일 내려받기`;
  button.setAttribute('aria-label', `${card.title} ${button.textContent}`);
  button.addEventListener('click', () => {
    const blob = new Blob([card.text], { type: `${mime};charset=utf-8` });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  return button;
}

const cardRenderers = new Map([
  ['map', imageCard], ['image', imageCard], ['table', tableCard], ['list', listCard], ['download', downloadCard],
]);

function addCards(article, cards, shown) {
  if (!Array.isArray(cards)) return false;
  let onlyFormats = true;
  for (const card of cards) {
    if (typeof card?.title !== 'string' || !card.title.trim()) continue;
    const content = cardRenderers.get(card.type)?.(card, shown);
    if (!content) continue;
    const container = document.createElement('div');
    container.className = 'guide-card';
    const title = document.createElement('h2');
    title.textContent = card.title;
    container.append(title, content);
    article.append(container);
    onlyFormats &&= card.type === 'table' || card.type === 'list';
  }
  return onlyFormats && article.childElementCount > 0;
}

function addAnswerItems(article, text, items, shown) {
  if (!Array.isArray(items) || !items.length || typeof text !== 'string'
      || !items.every(item => typeof item?.label === 'string' && typeof item.text === 'string' && item.text.trim())) {
    return text;
  }
  const plain = items.map(item => item.label ? item.label + '\n' + item.text : item.text).join('\n\n');
  if (text !== plain && !text.startsWith(plain + '\n\n')) return text;
  for (const item of items) {
    const block = document.createElement('div');
    block.className = 'guide-answer-item';
    if (item.label) {
      const heading = document.createElement('h2');
      heading.textContent = item.label;
      block.append(heading);
    }
    const body = document.createElement('p');
    body.textContent = item.text;
    block.append(body);
    appendCitations(block, item.sources, '이 항목의 출처', shown);
    article.append(block);
  }
  return text.slice(plain.length).trim();
}

function addMessage(label, text, sources, kind, cards, answerItems) {
  const article = document.createElement('article');
  article.className = kind;
  const name = document.createElement('strong');
  name.textContent = label;
  if (kind === 'guide') {
    const avatar = document.createElement('img');
    avatar.className = 'reply-avatar';
    avatar.alt = '';
    avatar.width = 40;
    avatar.height = 50;
    avatar.src = CHARACTER_ASSETS + persona + '-explaining.webp';
    name.prepend(avatar);
  }
  article.append(name);
  const cardContent = document.createDocumentFragment();
  const shown = new Set();
  const onlyFormats = addCards(cardContent, cards, shown);
  const unformatted = onlyFormats ? '' : addAnswerItems(article, text, answerItems, shown);
  if (typeof unformatted === 'string' && unformatted.trim()) {
    const body = document.createElement('p');
    body.textContent = unformatted;
    article.append(body);
  }
  article.append(cardContent);
  if (Array.isArray(sources)) appendCitations(article, sources.filter(source => !shown.has(source?.id)));
  messages.append(article);
  return article;
}

function showGuide(id, updateUrl = false) {
  if (!Object.hasOwn(guides, id)) id = 'aru';
  if (id === persona) return;
  if (persona) {
    if (activeRequest) {
      activeRequest.controller.abort();
      activeRequest.submitted.remove();
      question.value = activeRequest.message;
      activeRequest = null;
    }
    conversations.set(persona, {
      messages: Array.from(messages.children), contextToken, draft: question.value, scrollTop: transcript.scrollTop,
    });
  }
  persona = id;
  const guide = guides[id];
  const saved = conversations.get(id);
  contextToken = saved?.contextToken ?? null;
  for (const radio of radios) radio.checked = radio.value === id;
  document.querySelector('.conversation').dataset.persona = id;
  document.querySelector('#conversation-title').textContent = guide.title;
  document.querySelector('#guide-role').textContent = guide.role;
  document.querySelector('#hello').textContent = guide.greeting;
  document.querySelector('#introduction').textContent = guide.introduction;
  portrait.src = CHARACTER_ASSETS + id + '.webp';
  typingIndicator.hidden = true;
  thinkingAvatar.src = CHARACTER_ASSETS + id + '-thinking.webp';
  typingLabel.textContent = guide.name + '(고민 중)';
  question.placeholder = guide.name + '에게 질문을 남겨 보세요.';
  question.value = saved?.draft ?? '';
  statusNode.textContent = '';
  retry.hidden = true;
  directChat.hidden = true;
  question.readOnly = false;
  send.disabled = false;
  messages.replaceChildren(...(saved?.messages ?? []));
  starters.replaceChildren();
  starters.hidden = messages.childElementCount > 0;
  for (const suggestion of guide.starters) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = suggestion;
    button.addEventListener('click', () => {
      question.value = suggestion;
      form.requestSubmit();
    });
    starters.append(button);
  }
  transcript.scrollTop = saved?.scrollTop ?? 0;
  if (updateUrl) {
    const address = new URL(location.href);
    address.searchParams.set('persona', id);
    history.replaceState(null, '', address);
  }
  document.querySelector('.skip-link').href = location.pathname + location.search + '#main';
  if (embedded && window.parent !== window) {
    window.parent.postMessage({ type: 'rcp-persona-changed', persona: id }, location.origin);
  }
}

for (const radio of radios) {
  radio.addEventListener('change', () => showGuide(radio.value, true));
}
showGuide(new URLSearchParams(location.search).get('persona'));
window.addEventListener('popstate', () => showGuide(new URLSearchParams(location.search).get('persona')));
if (embedded && window.parent !== window) {
  window.addEventListener('message', (event) => {
    if (event.source === window.parent && event.origin === location.origin
        && event.data?.type === 'rcp-select-persona' && Object.hasOwn(guides, event.data.persona)) {
      showGuide(event.data.persona, true);
    }
  });
  window.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !event.isComposing && !event.defaultPrevented) {
      event.preventDefault();
      window.parent.postMessage({ type: 'rcp:chat:close' }, location.origin);
    }
  });
}

retry.addEventListener('click', () => form.requestSubmit());
function updateDirectChat() {
  const url = new URL('/asan/', GUIDE_ORIGIN);
  url.searchParams.set('persona', persona);
  const draft = question.value.trim();
  if (draft) url.hash = new URLSearchParams({ draft }).toString();
  directChat.href = url.href;
  directChat.textContent = guides[persona].title + ' 계속하기';
}
async function embeddedConnectionError() {
  if (navigator.onLine && navigator.permissions) {
    for (const name of ['local-network', 'local-network-access']) {
      try {
        const permission = await navigator.permissions.query({ name });
        if (permission.state === 'denied') {
          return '이 사이트의 로컬 네트워크 접근을 허용한 뒤 다시 보내 주세요.';
        }
      } catch {
        // Browsers support different versions of this permission.
      }
    }
  }
  return '연결 상태를 확인하고 다시 보내 주세요.';
}
question.addEventListener('input', () => {
  if (!directChat.hidden) {
    updateDirectChat();
    return;
  }
  if (!retry.hidden) {
    retry.hidden = true;
    statusNode.textContent = '';
  }
});
question.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!activeRequest) form.requestSubmit();
  }
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const message = question.value.trim();
  if (!message || activeRequest) return;
  const request = {
    controller: new AbortController(), message, submitted: addMessage('나', message, [], 'user'),
  };
  activeRequest = request;
  const timeout = setTimeout(() => request.controller.abort(), 180000);
  const restoreFocus = form.contains(document.activeElement) || starters.contains(document.activeElement);
  question.readOnly = true;
  send.disabled = true;
  retry.hidden = true;
  directChat.hidden = true;
  starters.hidden = true;
  statusNode.textContent = '';
  typingIndicator.hidden = false;
  question.value = '';
  transcript.scrollTop = transcript.scrollHeight;
  let errorMessage = '답변을 가져오지 못했어요. 잠시 뒤 다시 보내 주세요.';
  try {
    const response = await fetch(CHAT_API_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, persona, context_token: contextToken, client_session: clientSession }),
      signal: request.controller.signal,
    });
    if (response.status === 429) {
      errorMessage = '지금은 요청이 몰렸어요. 잠시 뒤 다시 보내 주세요.';
    } else if (response.status === 503) {
      errorMessage = '답변 준비가 지연됐어요. 잠시 뒤 다시 보내 주세요.';
    }
    if (!response.ok) throw new Error('Chat unavailable');
    const result = await response.json();
    if (activeRequest !== request) return;
    if (!result || (typeof result.message !== 'string' && !Array.isArray(result.cards))) {
      throw new Error('Invalid chat response');
    }
    const answer = addMessage(guides[persona].name, result.message, result.sources, 'guide', result.cards, result.answer_items);
    if (answer.childElementCount <= 1) {
      answer.remove();
      throw new Error('Empty chat response');
    }
    contextToken = result.context_token ?? null;
    statusNode.textContent = '';
    const offset = answer.getBoundingClientRect().top - transcript.getBoundingClientRect().top;
    transcript.scrollTop += offset - 12;
  } catch (error) {
    if (activeRequest !== request) return;
    if (error instanceof TypeError && embedded) {
      errorMessage = await embeddedConnectionError();
      if (activeRequest !== request) return;
    }
    request.submitted.remove();
    question.value = message;
    if (error instanceof TypeError && !embedded) {
      updateDirectChat();
      directChat.hidden = false;
      errorMessage = '서버에 바로 연결하면 작성한 질문을 이어서 보낼 수 있어요.';
    }
    statusNode.textContent = errorMessage;
    retry.hidden = false;
  } finally {
    clearTimeout(timeout);
    if (activeRequest === request) {
      typingIndicator.hidden = true;
      activeRequest = null;
      question.readOnly = false;
      send.disabled = false;
      if (restoreFocus && (document.activeElement === document.body || form.contains(document.activeElement))) {
        question.focus({ preventScroll: true });
      }
    }
  }
});
