/* ==========================================================================
   Web Research Agent —— 前端逻辑
   - 自由提问
   - 消费 /api/chat 的 NDJSON 流
   - 展示 web_search（Search API + Fetch API）的参数、搜索结果和正文
   - 最终答案做轻量 Markdown 渲染（标题/列表/表格/链接）
   ========================================================================== */
(() => {
  'use strict';

  const $ = (selector) => document.querySelector(selector);

  const els = {
    messages: null,
    welcome: null,
    input: null,
    composer: null,
    sendBtn: null,
    sendLabel: null,
    sendSpinner: null,
    modelSelect: null,
    maxSteps: null,
    countInput: null,
    fetchTop: null,
    clearBtn: null,
    keyWarning: null,
    statusPill: null,
    statusText: null,
    modelBadge: null,
    convTitle: null,
    convSub: null,
    exampleList: null,
    toast: null,
  };

  const state = {
    meta: null,
    running: false,
    history: [],
    turnSeq: 0,
    currentTurn: null,
    toastTimer: null,
  };

  const SETTINGS_KEY = 'web-research-agent-settings-v1';

  const EXAMPLES = [
    'DeepSeek V4.1 Flash 最近有什么更新？',
    '总结 https://api-docs.deepseek.com/guides/search 的内容',
    '2026 年 12 月有哪些重要的 AI 新闻？',
    '查一下 DeepSeek API 的模型名称和价格',
    '清华大学 2025 年有哪些重要的 AI 研究成果？',
    '今天北京天气怎么样？',
  ];

  // ───────────────────────── 初始化 ─────────────────────────────────────
  document.addEventListener('DOMContentLoaded', init);

  async function init() {
    cacheElements();
    bindEvents();
    renderExamples();
    autoResize();
    await loadMeta();
    restoreSettings();
    updateModelBadge();
    setStatus('就绪', 'idle');
    els.input.focus();
    maybeRunFromQuery();
  }

  function cacheElements() {
    els.messages = $('#messages');
    els.welcome = $('#welcome');
    els.input = $('#input');
    els.composer = $('#composer');
    els.sendBtn = $('#sendBtn');
    els.sendLabel = $('.send-label');
    els.sendSpinner = $('.send-spinner');
    els.modelSelect = $('#modelSelect');
    els.maxSteps = $('#maxSteps');
    els.countInput = $('#countInput');
    els.fetchTop = $('#fetchTop');
    els.clearBtn = $('#clearBtn');
    els.keyWarning = $('#keyWarning');
    els.statusPill = $('#statusPill');
    els.statusText = $('#statusText');
    els.modelBadge = $('#modelBadge');
    els.convTitle = $('#convTitle');
    els.convSub = $('#convSub');
    els.exampleList = $('#exampleList');
    els.toast = $('#toast');
  }

  function bindEvents() {
    els.composer.addEventListener('submit', onSubmit);
    els.input.addEventListener('input', autoResize);
    els.input.addEventListener('keydown', onKeyDown);
    els.modelSelect.addEventListener('change', () => {
      updateModelBadge();
      saveSettings();
    });
    els.maxSteps.addEventListener('change', saveSettings);
    els.countInput.addEventListener('change', saveSettings);
    els.fetchTop.addEventListener('change', saveSettings);
    els.clearBtn.addEventListener('click', clearConversation);
  }

  // ───────────────────────── 元数据 / 设置 ──────────────────────────────
  async function loadMeta() {
    try {
      const response = await fetch('/api/meta', { cache: 'no-store' });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const meta = await response.json();
      state.meta = meta;
      populateModels(meta.models, meta.default_model);
      if (meta.default_max_steps) els.maxSteps.value = String(meta.default_max_steps);
      if (meta.default_count) els.countInput.value = String(meta.default_count);
      if (meta.default_fetch_top !== undefined) {
        els.fetchTop.value = String(meta.default_fetch_top);
      }

      const warnings = [];
      if (!meta.api_key_configured) {
        warnings.push('未检测到 DEEPSEEK_API_KEY，发送任务会失败。请在环境变量中配置后重启服务。');
      }
      if (meta.tool_ready === false) {
        warnings.push(`联网工具加载失败：${meta.tool_error || '未知错误'}`);
      }
      if (warnings.length) showWarning(warnings.join('\n'));

      els.convSub.textContent =
        `模型 ${meta.default_model} · 唯一工具 web_search（Search + Fetch）· 流式事件`;
      updateModelBadge();
    } catch (error) {
      showWarning(`无法连接后端 /api/meta：${error.message}。请确认 web_app.py 已启动。`);
      populateModels(['deepseek-flash'], 'deepseek-flash');
    }
  }

  function populateModels(models, defaultModel) {
    els.modelSelect.innerHTML = '';
    const list = Array.isArray(models) && models.length ? models : ['deepseek-flash'];
    for (const model of list) {
      const option = document.createElement('option');
      option.value = model;
      option.textContent = model;
      els.modelSelect.append(option);
    }
    els.modelSelect.value = list.includes(defaultModel) ? defaultModel : list[0];
    updateModelBadge();
  }

  function updateModelBadge() {
    els.modelBadge.textContent = els.modelSelect.value || 'deepseek-flash';
  }

  function restoreSettings() {
    try {
      const raw = localStorage.getItem(SETTINGS_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (saved.model && [...els.modelSelect.options].some((o) => o.value === saved.model)) {
        els.modelSelect.value = saved.model;
      }
      if (saved.maxSteps) els.maxSteps.value = String(clamp(parseInt(saved.maxSteps, 10) || 6, 1, 12));
      if (saved.count) els.countInput.value = String(clamp(parseInt(saved.count, 10) || 5, 1, 10));
      if (saved.fetchTop !== undefined) {
        els.fetchTop.value = String(clamp(parseInt(saved.fetchTop, 10) || 0, 0, 5));
      }
      updateModelBadge();
    } catch (_) {
      /* ignore */
    }
  }

  function saveSettings() {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify({
        model: els.modelSelect.value,
        maxSteps: els.maxSteps.value,
        count: els.countInput.value,
        fetchTop: els.fetchTop.value,
      }));
    } catch (_) {
      /* ignore */
    }
  }

  // ───────────────────────── 示例 / 输入 ────────────────────────────────
  function renderExamples() {
    els.exampleList.innerHTML = '';
    for (const text of EXAMPLES) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'example';
      button.textContent = text;
      button.addEventListener('click', () => {
        els.input.value = text;
        autoResize();
        els.input.focus();
      });
      els.exampleList.append(button);
    }
  }

  function onKeyDown(event) {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!state.running) els.composer.requestSubmit();
    }
  }

  function autoResize() {
    els.input.style.height = 'auto';
    els.input.style.height = `${Math.min(els.input.scrollHeight, 160)}px`;
  }

  function onSubmit(event) {
    event.preventDefault();
    if (state.running) return;
    const text = els.input.value.trim();
    if (!text) {
      els.input.focus();
      return;
    }
    sendMessage(text);
  }

  // ───────────────────────── 发送 / 流式消费 ────────────────────────────
  async function sendMessage(text) {
    setRunning(true);
    setStatus('连接中…', 'running');
    els.welcome.classList.add('hidden');
    state.turnSeq += 1;
    els.convTitle.textContent = `任务 #${state.turnSeq}`;
    els.convSub.textContent = text.length > 64 ? `${text.slice(0, 64)}…` : text;

    addUserMessage(text);
    const turn = createTurn();
    state.currentTurn = turn;

    const maxSteps = parseInt(els.maxSteps.value, 10);
    const count = parseInt(els.countInput.value, 10);
    const fetchTop = parseInt(els.fetchTop.value, 10);
    const payload = {
      message: text,
      model: els.modelSelect.value || null,
      max_steps: clamp(Number.isFinite(maxSteps) ? maxSteps : 6, 1, 12),
      count: clamp(Number.isFinite(count) ? count : 5, 1, 10),
      fetch_top: clamp(Number.isFinite(fetchTop) ? fetchTop : 1, 0, 5),
      history: state.history.slice(-3),
    };

    let gotDone = false;
    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try {
          const body = await response.json();
          detail = body.detail || body.message || JSON.stringify(body);
        } catch (_) {
          /* ignore */
        }
        throw new Error(detail);
      }
      if (!response.body) throw new Error('当前浏览器不支持流式响应（ReadableStream）');

      const reader = response.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let newlineIndex;
        while ((newlineIndex = buffer.indexOf('\n')) >= 0) {
          const line = buffer.slice(0, newlineIndex).trim();
          buffer = buffer.slice(newlineIndex + 1);
          if (!line) continue;
          let event;
          try {
            event = JSON.parse(line);
          } catch (_) {
            continue;
          }
          if (event.type === 'done') gotDone = true;
          handleEvent(event, turn);
        }
      }

      if (buffer.trim()) {
        try {
          const event = JSON.parse(buffer);
          if (event.type === 'done') gotDone = true;
          handleEvent(event, turn);
        } catch (_) {
          /* ignore trailing partial line */
        }
      }
      if (!gotDone) addErrorCard(turn, '连接提前结束：没有收到 done 事件。');
    } catch (error) {
      addErrorCard(turn, error?.message || String(error));
      setStatus('出错', 'error');
    } finally {
      if (!turn.finalAnswer && !turn.error) {
        addErrorCard(turn, '没有收到 Final Answer。');
      }
      finalizeTurn(turn);
      setRunning(false);
      if (turn.finalAnswer) {
        state.history.push({ user: text, assistant: turn.finalAnswer });
        if (state.history.length > 10) state.history = state.history.slice(-10);
      }
      state.currentTurn = null;
      els.input.focus();
    }
  }

  // ───────────────────────── 事件处理 ──────────────────────────────────
  function handleEvent(event, turn) {
    const stick = isNearBottom();
    const step = Number.isFinite(event.step) ? event.step : 0;
    turn.lastStep = Math.max(turn.lastStep || 0, step);

    switch (event.type) {
      case 'start':
        setStatus('思考中…', 'running');
        if (event.data?.model) {
          els.modelBadge.textContent = event.data.model;
          if (![...els.modelSelect.options].some((o) => o.value === event.data.model)) {
            const option = document.createElement('option');
            option.value = event.data.model;
            option.textContent = event.data.model;
            els.modelSelect.append(option);
            els.modelSelect.value = event.data.model;
          }
        }
        break;

      case 'model':
        addThoughtText(turn, event.data?.content || event.data?.reasoning || '', event.elapsed_s);
        setStatus('思考中…', 'running');
        break;

      case 'tool_start':
        setStatus('调用 web_search…', 'running');
        addToolStartCard(turn, event);
        break;

      case 'tool_result':
        setStatus('处理搜索结果…', 'running');
        addToolResult(turn, event);
        break;

      case 'final':
        setStatus('生成答案…', 'running');
        addFinalCard(turn, event);
        scrollToBottom(true);
        break;

      case 'error':
        setStatus('出错', 'error');
        addErrorCard(turn, event.data?.message || '未知错误');
        break;

      case 'done':
        turn.done = event.data || {};
        setStatus('就绪', 'idle');
        updateTurnMeta(turn);
        break;

      case 'ping':
      default:
        break;
    }

    if (stick) scrollToBottom();
  }

  // ───────────────────────── 消息 / 时间线 ──────────────────────────────
  function addUserMessage(text) {
    const wrap = el('div', 'msg user');
    wrap.append(el('div', 'bubble', text), el('div', 'avatar', '你'));
    els.messages.append(wrap);
    scrollToBottom(true);
  }

  function createTurn() {
    const wrap = el('div', 'msg assistant');
    const avatar = el('div', 'avatar', 'AI');
    const turnEl = el('div', 'turn');
    const head = el('div', 'turn-head');
    const title = el('span', 'turn-title', '研究任务');
    const meta = el('span', 'turn-meta', '进行中…');
    head.append(title, meta);
    const timeline = el('div', 'timeline');
    turnEl.append(head, timeline);
    wrap.append(avatar, turnEl);
    els.messages.append(wrap);
    scrollToBottom(true);

    return {
      el: wrap,
      timeline,
      meta,
      finalEl: null,
      finalAnswer: '',
      toolCalls: 0,
      pending: new Map(),
      error: false,
      done: null,
      lastStep: 0,
      started: performance.now(),
    };
  }

  function addThoughtText(turn, content, elapsed) {
    let text = String(content || '').trim();
    text = text.replace(/^Thought\s*[:：]\s*/i, '');
    if (!text) return;

    const wrap = el('div', 'event done');
    const details = el('details', 'thought');
    const summary = el('summary');
    summary.append(
      el('span', 'proto-badge thought', 'THOUGHT'),
      document.createTextNode(' 模型输出'),
      el('span', 'time-tag', fmtSec(elapsed)),
    );
    details.append(summary, el('div', 'thought-body', text));
    if (text.length < 700) details.open = true;
    wrap.append(details);
    turn.timeline.append(wrap);
  }

  function toolLabel(tool) {
    return tool === 'web_search' ? 'web_search · 联网搜索与读取' : (tool || 'unknown');
  }

  function normalizeTool(tool) {
    return String(tool || '').trim().toLowerCase().replace(/-/g, '_');
  }

  function toolCardKey(event) {
    const data = event.data || {};
    return data.call_id || `step-${event.step ?? 0}`;
  }

  function addToolStartCard(turn, event) {
    const data = event.data || {};
    const tool = normalizeTool(data.tool);
    const args = data.arguments || {};

    const wrap = el('div', 'event running');
    const card = el('div', 'card running');
    const head = el('div', 'card-head');
    const badges = el('span', 'badge-group');
    badges.append(el('span', 'proto-badge call', 'FUNCTION CALLING'));
    head.append(badges, el('span', 'tool-name', toolLabel(tool)));

    const timeTag = el('span', 'time-tag', '等待返回');
    head.append(el('span', 'step-tag', `STEP ${event.step ?? '—'}`), timeTag);

    const body = el('div', 'card-body');
    body.append(renderArguments(args));
    body.append(el('div', 'hint', 'DeepSeek Search API + Fetch API · 由 agent 进程内执行'));

    const pending = el('div', 'pending');
    pending.append(el('span', 'spinner'), document.createTextNode(' 正在搜索网页并抓取正文…'));
    body.append(pending);

    card.append(head, body);
    wrap.append(card);
    turn.timeline.append(wrap);

    const entry = { wrap, card, body, head, badges, timeTag, tool, result: null };
    turn.pending.set(toolCardKey(event), entry);
  }

  function addToolResult(turn, event) {
    const data = event.data || {};
    const key = toolCardKey(event);
    const pending = turn.pending.get(key);

    if (pending) {
      fillToolCard(pending, data, event.elapsed_s);
      turn.pending.delete(key);
    } else {
      // 没有匹配到 start 时也展示结果，避免信息丢失
      const wrap = el('div', 'event done');
      const card = el('div', 'card');
      const head = el('div', 'card-head');
      const badges = el('span', 'badge-group');
      badges.append(el('span', 'proto-badge call', 'FUNCTION CALLING'));
      head.append(badges, el('span', 'tool-name', toolLabel(normalizeTool(data.tool))));
      head.append(
        el('span', 'step-tag', `STEP ${event.step ?? '—'}`),
        el('span', 'time-tag', fmtSec(event.elapsed_s)),
      );
      const body = el('div', 'card-body');
      body.append(renderArguments(data.arguments || {}));
      const block = el('div', 'result-block');
      renderToolResult(data.result, block);
      body.append(block);
      addModeBadges(badges, data.result);
      card.append(head, body);
      wrap.append(card);
      turn.timeline.append(wrap);
    }
    turn.toolCalls += 1;
  }

  function fillToolCard(entry, data, elapsed) {
    entry.wrap.classList.remove('running');
    entry.wrap.classList.add('done');
    entry.card.classList.remove('running');
    entry.timeTag.textContent = fmtSec(elapsed);

    const pendingRow = entry.body.querySelector('.pending');
    if (pendingRow) pendingRow.remove();

    addModeBadges(entry.badges, data.result);
    const block = el('div', 'result-block');
    renderToolResult(data.result, block);
    entry.body.append(block);
    entry.result = data.result;
  }

  function addModeBadges(group, result) {
    if (!result) return;
    if (result.ok === false) {
      group.append(el('span', 'proto-badge error', 'ERROR'));
      return;
    }
    if (result.mode === 'search') {
      group.append(el('span', 'proto-badge search', 'SEARCH'));
    }
    if (result.mode === 'fetch' || (result.mode === 'search' && result.fetched > 0)) {
      group.append(el('span', 'proto-badge fetch', 'FETCH'));
    }
  }

  function renderToolResult(result, container) {
    if (!result || typeof result !== 'object') {
      container.append(el('div', 'error-text', '工具没有返回有效结果。'));
      return;
    }
    if (result.ok === false) {
      container.append(el('div', 'error-text', result.error || '联网工具执行失败。'));
      container.append(rawJson(result));
      return;
    }
    if (result.mode === 'fetch') {
      renderFetchResult(result, container);
      return;
    }
    renderSearchResult(result, container);
  }

  function renderSearchResult(result, container) {
    const kv = el('div', 'kv');
    kv.append(kvItem('query', result.query || '—'));
    kv.append(kvItem('results', result.count ?? 0));
    if (result.fetched !== undefined) kv.append(kvItem('fetched', result.fetched));
    if (result.fetch_top !== undefined) kv.append(kvItem('fetch_top', result.fetch_top));
    if (result.elapsed_ms !== undefined) kv.append(kvItem('elapsed', fmtMs(result.elapsed_ms)));
    if (result.api) kv.append(kvItem('api', result.api));
    container.append(kv);

    if (result.query_truncated) {
      container.append(el('div', 'hint bad', '查询超过 128 字符，已按 API 限制截断。'));
    }

    const results = Array.isArray(result.results) ? result.results : [];
    if (!results.length) {
      container.append(el('div', 'hint', '没有找到搜索结果，可以换一个查询。'));
      container.append(rawJson(result));
      return;
    }

    const list = el('div', 'web-results');
    results.forEach((item, index) => {
      const block = el('div', 'result-item');

      const head = el('div', 'result-head');
      head.append(el('span', 'result-index', String(index + 1)));
      head.append(linkOrText(item.title || item.url || '（无标题）', item.url, 'result-title'));
      if (typeof item.rerank_score === 'number') {
        head.append(el('span', 'result-score', `score ${item.rerank_score.toFixed(2)}`));
      }
      block.append(head);

      block.append(el('div', 'result-url', item.url || '—'));

      const meta = el('div', 'result-meta');
      if (item.site_name) meta.append(el('span', null, item.site_name));
      meta.append(el('span', null, `时间 ${formatDate(item.date)}`));
      if (item.authority !== undefined && item.authority !== null) {
        meta.append(el('span', null, `authority ${item.authority}`));
      }
      block.append(meta);

      const summaryText = item.summary || item.snippet || '（无摘要）';
      const summaryTruncated = summaryText.length > 420;
      block.append(el('div', 'result-summary',
        summaryTruncated ? `${summaryText.slice(0, 420)}…` : summaryText));
      if (summaryTruncated) {
        const summaryDetails = el('details', 'result-details');
        summaryDetails.append(
          el('summary', null, '查看完整摘要'),
          el('pre', null, summaryText),
        );
        block.append(summaryDetails);
      }

      const fetchBox = el('div', 'result-fetch');
      if (item.fetch_ok) {
        fetchBox.append(el('span', 'fetch-badge',
          `已抓取全文 · ${item.content_chars ?? 0} 字符`
          + (item.content_truncated ? '（已截断）' : '')));
        const details = el('details', 'result-details');
        details.append(
          el('summary', null, '查看抓取的网页正文'),
          el('pre', null, item.content || '（正文为空）'),
        );
        fetchBox.append(details);
      } else if (item.fetch_error) {
        fetchBox.append(el('span', 'fetch-badge no', `抓取失败：${item.fetch_error}`));
      } else {
        fetchBox.append(el('span', 'fetch-badge no', '摘要模式，未抓取全文'));
      }
      block.append(fetchBox);
      list.append(block);
    });
    container.append(list);
    container.append(rawJson(result));
  }

  function renderFetchResult(result, container) {
    const kv = el('div', 'kv');
    kv.append(kvItem('url', result.url || '—'));
    kv.append(kvItem('title', result.title || '（无标题）'));
    if (result.content_chars !== undefined) kv.append(kvItem('chars', result.content_chars));
    if (result.content_truncated) kv.append(kvItem('truncated', 'true'));
    if (result.elapsed_ms !== undefined) kv.append(kvItem('elapsed', fmtMs(result.elapsed_ms)));
    if (result.api) kv.append(kvItem('api', result.api));
    container.append(kv);

    const details = el('details', 'result-details');
    details.open = true;
    details.append(
      el('summary', null, `网页正文${result.content_truncated ? '（已截断）' : ''}`),
      el('pre', 'content-preview', result.content || '（页面没有正文）'),
    );
    container.append(details);
    container.append(rawJson(result));
  }

  function addFinalCard(turn, event) {
    const answer = String(event.data?.answer || '').trim() || '（模型没有返回文字答案）';
    turn.finalAnswer = answer;

    if (turn.finalEl) {
      const body = turn.finalEl.querySelector('.final-body');
      if (body) body.innerHTML = renderMarkdown(answer);
      return;
    }

    const box = el('div', 'final');
    const head = el('div', 'final-head');
    head.append(el('span', 'proto-badge final', 'FINAL ANSWER'));

    const copy = el('button', 'final-copy', '复制');
    copy.type = 'button';
    copy.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(answer);
        copy.textContent = '已复制';
        setTimeout(() => { copy.textContent = '复制'; }, 1200);
      } catch (_) {
        showToast('复制失败，请手动选择文本。');
      }
    });
    head.append(copy);

    const body = el('div', 'final-body');
    body.innerHTML = renderMarkdown(answer);
    box.append(head, body);
    turn.timeline.append(box);
    turn.finalEl = box;
  }

  function addErrorCard(turn, message) {
    const wrap = el('div', 'event error');
    const card = el('div', 'card error-card');
    const head = el('div', 'card-head');
    head.append(
      el('span', 'proto-badge error', 'ERROR'),
      el('span', 'tool-name', 'agent'),
    );
    const body = el('div', 'card-body');
    body.append(el('div', 'error-text', message || '未知错误'));
    card.append(head, body);
    wrap.append(card);
    turn.timeline.append(wrap);
    turn.error = true;
  }

  function finalizeTurn(turn) {
    clearPending(turn);
    updateTurnMeta(turn);
    if (turn.error) {
      setStatus('出错', 'error');
    } else {
      setStatus('就绪', 'idle');
    }
  }

  function updateTurnMeta(turn) {
    const data = turn.done || {};
    const steps = data.steps || turn.toolCalls || 0;
    const elapsed = typeof data.elapsed_s === 'number'
      ? data.elapsed_s
      : (performance.now() - turn.started) / 1000;
    let text = `${steps} 次工具调用 · ${fmtSec(elapsed)}`;
    if (data.usage) {
      const tokens = (data.usage.prompt || 0) + (data.usage.completion || 0);
      if (tokens) text += ` · ${fmtTokens(tokens)} tokens`;
    }
    if (data.forced_summary) text += ' · 预算用完收尾';
    turn.meta.textContent = text;
  }

  function clearPending(turn) {
    for (const entry of turn.pending.values()) {
      entry.wrap.classList.remove('running');
      entry.wrap.classList.add('error');
      entry.card.classList.remove('running');
      const row = entry.body.querySelector('.pending');
      if (row) {
        row.className = 'error-text';
        row.textContent = '工具没有返回结果（agent 已结束）。';
      }
    }
    turn.pending.clear();
  }

  // ───────────────────────── 参数 / 结果小部件 ──────────────────────────
  function renderArguments(args) {
    const dl = el('dl', 'args');
    if (!args || typeof args !== 'object' || Array.isArray(args)) {
      dl.append(el('dt', null, 'args'), el('dd', null, String(args ?? '—')));
      return dl;
    }
    const entries = Object.entries(args).filter(([, value]) => value !== undefined && value !== null && value !== '');
    if (!entries.length) {
      dl.append(el('dt', null, '—'), el('dd', null, '（无参数）'));
      return dl;
    }
    for (const [key, value] of entries) {
      dl.append(el('dt', null, key), el('dd', null,
        typeof value === 'string' ? value : JSON.stringify(value)));
    }
    return dl;
  }

  function rawJson(payload) {
    const details = el('details', 'raw');
    details.append(
      el('summary', null, '查看原始 JSON'),
      el('pre', null, JSON.stringify(payload, null, 2)),
    );
    return details;
  }

  function kvItem(label, value) {
    const span = document.createElement('span');
    const strong = document.createElement('b');
    strong.textContent = `${label}: `;
    span.append(strong, document.createTextNode(String(value)));
    return span;
  }

  function linkOrText(text, url, className) {
    const label = text || url || '—';
    if (/^https?:\/\//i.test(url || '')) {
      const link = el('a', className, label);
      link.href = url;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      return link;
    }
    return el('span', className, label);
  }

  function formatDate(value) {
    if (!value) return '未知';
    const text = String(value);
    return text.length >= 10 ? text.slice(0, 10) : text;
  }

  // ───────────────────────── 轻量 Markdown ──────────────────────────────
  function renderMarkdown(text) {
    const lines = String(text || '').replace(/\r\n?/g, '\n').split('\n');
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();
      if (!trimmed) {
        i += 1;
        continue;
      }

      if (trimmed.startsWith('```')) {
        const code = [];
        i += 1;
        while (i < lines.length && !lines[i].trim().startsWith('```')) {
          code.push(lines[i]);
          i += 1;
        }
        i += 1;
        out.push(`<pre><code>${escapeHtml(code.join('\n'))}</code></pre>`);
        continue;
      }

      if (trimmed.includes('|') && i + 1 < lines.length
        && isTableSeparator(lines[i + 1])) {
        const header = parseTableRow(trimmed);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
          rows.push(parseTableRow(lines[i]));
          i += 1;
        }
        const headHtml = header.map((cell) => `<th>${renderInline(cell)}</th>`).join('');
        const bodyHtml = rows.map((row) => `<tr>${row.map((cell) =>
          `<td>${renderInline(cell)}</td>`).join('')}</tr>`).join('');
        out.push(`<div class="table-wrap"><table><thead><tr>${headHtml}</tr></thead>`
          + `<tbody>${bodyHtml}</tbody></table></div>`);
        continue;
      }

      const heading = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (heading) {
        const level = Math.min(heading[1].length + 2, 5);
        out.push(`<h${level}>${renderInline(heading[2])}</h${level}>`);
        i += 1;
        continue;
      }

      if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
        out.push('<hr>');
        i += 1;
        continue;
      }

      if (trimmed.startsWith('>')) {
        const quote = [];
        while (i < lines.length && lines[i].trim().startsWith('>')) {
          quote.push(lines[i].trim().replace(/^>\s?/, ''));
          i += 1;
        }
        out.push(`<blockquote>${quote.map(renderInline).join('<br>')}</blockquote>`);
        continue;
      }

      if (/^\s*[-*+]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*[-*+]\s+/, ''));
          i += 1;
        }
        out.push(`<ul>${items.map((item) => `<li>${renderInline(item)}</li>`).join('')}</ul>`);
        continue;
      }

      if (/^\s*\d+[.)]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*\d+[.)]\s+/, ''));
          i += 1;
        }
        out.push(`<ol>${items.map((item) => `<li>${renderInline(item)}</li>`).join('')}</ol>`);
        continue;
      }

      out.push(`<p>${renderInline(trimmed)}</p>`);
      i += 1;
    }

    return out.join('\n');
  }

  function isTableSeparator(line) {
    const text = line.trim();
    return text.includes('|') && text.includes('-') && /^[\s|:\-]+$/.test(text);
  }

  function parseTableRow(line) {
    let text = line.trim();
    if (text.startsWith('|')) text = text.slice(1);
    if (text.endsWith('|')) text = text.slice(0, -1);
    return text.split('|').map((cell) => cell.trim());
  }

  function renderInline(text) {
    let html = escapeHtml(text);
    const codeSpans = [];
    html = html.replace(/`([^`\n]+)`/g, (match, code) => {
      const token = `\u0000CODE${codeSpans.length}\u0000`;
      codeSpans.push(code);
      return token;
    });
    html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    html = linkify(html);
    html = html.replace(/\u0000CODE(\d+)\u0000/g,
      (match, index) => `<code>${codeSpans[Number(index)]}</code>`);
    return html;
  }

  function linkify(html) {
    const pattern = /\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)|(https?:\/\/[^\s<>"']+)/g;
    return html.replace(pattern, (match, label, mdUrl, bareUrl) => {
      let url = mdUrl || bareUrl;
      let trailing = '';
      if (!mdUrl) {
        const suffix = url.match(/[.,;:!?，。；：！？、）)\]]+$/);
        if (suffix) {
          trailing = suffix[0];
          url = url.slice(0, -trailing.length);
        }
      }
      if (!/^https?:\/\//i.test(url)) return match;
      const text = label || url;
      return `<a href="${url}" target="_blank" rel="noopener noreferrer">${text}</a>${trailing}`;
    });
  }

  // ───────────────────────── 小工具 ─────────────────────────────────────
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function fmtSec(value) {
    if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
    if (value < 0.001) return `${(value * 1000).toFixed(2)}ms`;
    if (value < 1) return `${Math.round(value * 1000)}ms`;
    return `${value.toFixed(1)}s`;
  }

  function fmtMs(value) {
    if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
    return value >= 1000 ? `${(value / 1000).toFixed(1)}s` : `${value.toFixed(1)}ms`;
  }

  function fmtTokens(value) {
    if (typeof value !== 'number' || !Number.isFinite(value)) return '0';
    return value >= 1000 ? `${(value / 1000).toFixed(1)}k` : String(value);
  }

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  function isNearBottom() {
    return els.messages.scrollHeight - els.messages.scrollTop - els.messages.clientHeight < 180;
  }

  function scrollToBottom(force = false) {
    if (force || isNearBottom()) {
      els.messages.scrollTop = els.messages.scrollHeight;
    }
  }

  function setRunning(running) {
    state.running = running;
    els.sendBtn.disabled = running;
    els.sendSpinner.classList.toggle('hidden', !running);
    els.sendLabel.textContent = running ? '运行中' : '发送';
  }

  function setStatus(text, kind) {
    els.statusText.textContent = text;
    els.statusPill.className = `status ${kind || 'idle'}`;
  }

  function showWarning(text) {
    els.keyWarning.textContent = text;
    els.keyWarning.classList.remove('hidden');
  }

  function showToast(message, duration = 6000) {
    els.toast.textContent = message;
    els.toast.classList.remove('hidden');
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      els.toast.classList.add('hidden');
    }, duration);
  }

  function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, (char) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    }[char]));
  }

  function clearConversation() {
    if (state.running) {
      showToast('当前任务还在运行，请等待完成后再清空。');
      return;
    }
    els.messages.querySelectorAll('.msg').forEach((node) => node.remove());
    state.history = [];
    state.turnSeq = 0;
    state.currentTurn = null;
    els.welcome.classList.remove('hidden');
    els.convTitle.textContent = '新任务';
    els.convSub.textContent = '输入需要联网的问题，观察 Agent 搜索与阅读网页';
    els.input.value = '';
    autoResize();
    setStatus('就绪', 'idle');
    els.input.focus();
  }

  // ───────────────────────── 深链：?q=...&autorun=1 ──────────────────────
  function maybeRunFromQuery() {
    try {
      const params = new URLSearchParams(window.location.search);
      const query = params.get('q');
      const model = params.get('model');
      if (model && [...els.modelSelect.options].some((o) => o.value === model)) {
        els.modelSelect.value = model;
        updateModelBadge();
      }
      const maxSteps = params.get('max_steps');
      if (maxSteps) els.maxSteps.value = String(clamp(parseInt(maxSteps, 10) || 6, 1, 12));
      const count = params.get('count');
      if (count) els.countInput.value = String(clamp(parseInt(count, 10) || 5, 1, 10));
      const fetchTop = params.get('fetch_top');
      if (fetchTop !== null) els.fetchTop.value = String(clamp(parseInt(fetchTop, 10) || 0, 0, 5));
      if (!query) return;
      els.input.value = query;
      autoResize();
      if (params.get('autorun') === '1') {
        setTimeout(() => {
          if (!state.running) sendMessage(query);
        }, 250);
      }
    } catch (_) {
      /* ignore */
    }
  }
})();
