'use strict';

window.bookNarration = (() => {
  const bar = document.createElement('section');
  bar.id = 'narration-bar';
  bar.className = 'narration-bar';
  bar.setAttribute('aria-label', '쪽별 낭독');
  bar.innerHTML = `
    <span class="narration-label">쪽별 낭독</span>
    <div id="listen-pages" class="listen-pages"></div>
    <span id="narration-empty" hidden>이 쪽은 빈 면입니다.</span>
    <button id="narration-stop" class="narration-stop" type="button" hidden>정지</button>
    <label class="narration-rate"><span class="sr-only">낭독 속도</span>
      <select id="narration-rate" title="낭독 속도"><option value="0.85">0.85배</option><option value="1" selected>1배</option><option value="1.2">1.2배</option></select>
    </label>
    <span id="narration-message" role="status"></span>`;
  const audio = document.createElement('audio');
  audio.id = 'page-audio';
  audio.preload = 'none';
  audio.hidden = true;
  document.body.append(audio);
  const pageButtons = bar.querySelector('#listen-pages');
  const stopButton = bar.querySelector('#narration-stop');
  const speed = bar.querySelector('#narration-rate');
  const message = bar.querySelector('#narration-message');
  let activePage = 0;
  let revision = 0;
  let pageSet = '';

  function refresh() {
    for (const button of pageButtons.children) {
      const number = Number(button.dataset.listenPage);
      const active = number === activePage;
      const playing = active && !audio.paused;
      const action = playing ? '일시정지' : active ? '이어듣기' : '듣기';
      button.dataset.playing = String(playing);
      button.textContent = button.dataset.name + ' ' + action;
      button.setAttribute('aria-label', [button.dataset.name, button.dataset.label, action].filter(Boolean).join(' '));
    }
    stopButton.hidden = activePage === 0;
  }

  function stop() {
    ++revision;
    activePage = 0;
    if (audio.hasAttribute('src')) {
      audio.pause();
      audio.removeAttribute('src');
      audio.load();
    }
    message.textContent = '';
    refresh();
  }

  function failed() {
    stop();
    message.textContent = '음성을 불러오지 못했습니다. 듣기를 눌러 다시 시도해 주세요.';
  }

  function toggle(number, page) {
    if (activePage === number && !audio.paused) {
      audio.pause();
      refresh();
      return;
    }
    if (activePage !== number) {
      stop();
      activePage = number;
      audio.src = page.audio;
    }
    const request = ++revision;
    audio.defaultPlaybackRate = audio.playbackRate = Number(speed.value);
    const playing = audio.play();
    refresh();
    void playing.catch(error => {
      if (request === revision && error.name !== 'AbortError') failed();
    });
  }

  function show(numbers, host, pages) {
    if (bar.parentElement !== host) host.append(bar);
    const available = numbers.filter(n => pages[n - 1]?.audio);
    if (activePage && !available.includes(activePage)) stop();
    const key = available.map(n => n + ':' + pages[n - 1].audio).join(',');
    if (pageSet !== key) {
      pageSet = key;
      message.textContent = '';
      pageButtons.replaceChildren(...available.map(number => {
        const page = pages[number - 1];
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'listen-button';
        button.dataset.listenPage = String(number);
        button.dataset.name = page.shortLabel || number + '쪽';
        button.dataset.label = page.label === page.shortLabel ? '' : page.label.split(' · ').at(-1);
        button.addEventListener('click', () => toggle(number, page));
        return button;
      }));
    }
    bar.querySelector('#narration-empty').hidden = available.length > 0;
    speed.parentElement.hidden = !available.length;
    refresh();
  }

  speed.addEventListener('change', () => { audio.defaultPlaybackRate = audio.playbackRate = Number(speed.value); });
  stopButton.addEventListener('click', () => {
    const button = pageButtons.querySelector('[data-listen-page="' + activePage + '"]');
    stop();
    button?.focus({preventScroll: true});
  });
  audio.addEventListener('play', refresh);
  audio.addEventListener('pause', refresh);
  audio.addEventListener('ended', () => { if (audio.ended) stop(); });
  audio.addEventListener('error', () => { if (activePage && audio.error) failed(); });
  window.addEventListener('pagehide', stop);
  return {show, stop};
})();
