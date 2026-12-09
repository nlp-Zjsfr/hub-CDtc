/* ==========================================================================
   ReAct Agent Playground —— 前端逻辑
   - 自由输入任务
   - 消费 /api/chat 的 NDJSON 流
   - 把 action / observation / tool_call 渲染成可核对的时间线
   ========================================================================== */
(() => {
  'use strict';

  // ───────────────────────── 元素与状态 ─────────────────────────────────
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
    methodSelect: null,
    methodHint: null,
    maxSteps: null,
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

  const SETTINGS_KEY = 'react-agent-settings-v1';

  const EXAMPLES = [
    '判断“什么时候还款”和“什么时候能进行还款”是否相似',
    '计算 (23*7+5)/2 的值',
    '先判断“什么时候还款”和“钱包密码忘了”是否相似；只有相似才计算 2**10',
    '用 bm25 方法判断“怎么改卡还款”和“怎样变更还款卡”是否相似',
    '判断“我要还款”和“怎么还款”是否相似，并告诉我相似度分数和阈值',
  ];

  const FALLBACK_METHODS = [
    { method: 'auto', label: '自动（CrossEncoder 优先）', available: true,
      description: '让 agent 自己选；工具默认 CrossEncoder 优先，缺 checkpoint 时退回 BM25' },
    { method: 'all', label: '全部方法 + 多数投票', available: true,
      description: '在同一进程里跑 edit/tfidf/bm25/biencoder/crossencoder，再多数投票；较慢' },
    { method: 'crossencoder', label: 'CrossEncoder', available: true,
      description: '测试集 F1 最高，推荐' },
    { method: 'biencoder', label: 'BiEncoder(cosine)', available: true,
      description: '双塔句向量余弦' },
    { method: 'biencoder_triplet', label: 'BiEncoder(triplet)', available: true,
      description: 'triplet + 难负例训练' },
    { method: 'bm25', label: 'BM25', available: true, description: '快速词面方法' },
    { method: 'tfidf', label: 'TF-IDF(char 1-3)', available: true,
      description: '字符 n-gram 余弦' },
    { method: 'edit', label: '编辑距离', available: true,
      description: '归一化 Levenshtein，最快' },
    { method: 'llm', label: 'DeepSeek zero-shot', available: true,
      description: '再调用一次 DeepSeek 判断' },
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
    updateMethodHint();
    setStatus('就绪', 'idle');
    els.input.focus();
    maybeRunFromQuery();
  }

  function maybeRunFromQuery() {
    try {
      const params = new URLSearchParams(window.location.search);
      const query = params.get('q');
      const method = params.get('method');
      if (method && [...els.methodSelect.options].some((o) => o.value === method && !o.disabled)) {
        els.methodSelect.value = method;
        updateMethodHint();
      }
      const model = params.get('model');
      if (model && [...els.modelSelect.options].some((o) => o.value === model)) {
        els.modelSelect.value = model;
        updateModelBadge();
      }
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

  function cacheElements() {
    els.messages = $('#messages');
    els.welcome = $('#welcome');
    els.input = $('#input');
    els.composer = $('#composer');
    els.sendBtn = $('#sendBtn');
    els.sendLabel = $('.send-label');
    els.sendSpinner = $('.send-spinner');
    els.modelSelect = $('#modelSelect');
    els.methodSelect = $('#methodSelect');
    els.methodHint = $('#methodHint');
    els.maxSteps = $('#maxSteps');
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
    els.methodSelect.addEventListener('change', () => {
      updateMethodHint();
      saveSettings();
    });
    els.maxSteps.addEventListener('change', saveSettings);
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
      populateMethods(meta.methods, meta.default_method);

      const warnings = [];
      if (!meta.api_key_configured) {
        warnings.push('未检测到 DEEPSEEK_API_KEY，发送任务会失败。请在环境变量中配置后重启服务。');
      }
      if (!meta.calculator_ready) {
        warnings.push(`计算器工具加载失败：${meta.calculator_error || '未知错误'}`);
      }
      if (warnings.length) showWarning(warnings.join('\n'));

      els.convSub.textContent = `模型 ${meta.default_model} · ${meta.methods.length} 个相似度方法 · 流式事件`;
    } catch (error) {
      showWarning(`无法连接后端 /api/meta：${error.message}。请确认 web_app.py 已启动。`);
      populateModels(['deepseek-flash'], 'deepseek-flash');
      populateMethods(FALLBACK_METHODS, 'auto');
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

  function populateMethods(methods, defaultMethod) {
    els.methodSelect.innerHTML = '';
    const list = Array.isArray(methods) && methods.length ? methods : FALLBACK_METHODS;
    for (const item of list) {
      const option = document.createElement('option');
      option.value = item.method;
      const label = item.label || item.method;
      option.textContent = item.available === false ? `${label}（不可用）` : label;
      option.disabled = item.available === false;
      option.dataset.description = item.description || '';
      els.methodSelect.append(option);
    }
    const preferred = list.some((item) => item.method === defaultMethod && item.available !== false)
      ? defaultMethod
      : (list.find((item) => item.method === 'auto' && item.available !== false)?.method || list[0].method);
    els.methodSelect.value = preferred;
    updateMethodHint();
  }

  function updateModelBadge() {
    els.modelBadge.textContent = els.modelSelect.value || 'deepseek-flash';
  }

  function updateMethodHint() {
    const option = els.methodSelect.selectedOptions[0];
    if (!option) return;
    let text = option.dataset.description || '';
    if (option.value === 'all') {
      text += text ? '（约 12–15 秒）' : '约 12–15 秒';
    }
    if (option.disabled) {
      text = '该方法当前不可用：缺少模型文件或 API key。';
    }
    els.methodHint.textContent = text;
    els.methodHint.classList.toggle('bad', option.disabled);
  }

  function restoreSettings() {
    try {
      const raw = localStorage.getItem(SETTINGS_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (saved.model && [...els.modelSelect.options].some((o) => o.value === saved.model)) {
        els.modelSelect.value = saved.model;
      }
      if (saved.method && [...els.methodSelect.options].some((o) => o.value === saved.method && !o.disabled)) {
        els.methodSelect.value = saved.method;
      }
      if (saved.maxSteps) {
        els.maxSteps.value = String(clamp(parseInt(saved.maxSteps, 10) || 8, 1, 20));
      }
      updateModelBadge();
      updateMethodHint();
    } catch (_) {
      /* localStorage 不可用时忽略 */
    }
  }

  function saveSettings() {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify({
        model: els.modelSelect.value,
        method: els.methodSelect.value,
        maxSteps: els.maxSteps.value,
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

    const payload = {
      message: text,
      method: els.methodSelect.value || 'auto',
      max_steps: clamp(parseInt(els.maxSteps.value, 10) || 8, 1, 20),
      model: els.modelSelect.value || null,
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
        addThoughtCard(turn, event);
        setStatus('思考中…', 'running');
        break;

      case 'action':
        setStatus(`调用 ${prettyTool(event.data?.tool)}…`, 'running');
        addActionCard(turn, event);
        break;

      case 'observation':
        setStatus('处理工具结果…', 'running');
        addObservation(turn, event);
        break;

      case 'tool_call':
        setStatus('处理工具结果…', 'running');
        addToolCallCard(turn, event);
        break;

      case 'final':
        setStatus('生成最终答案…', 'running');
        addFinalCard(turn, event);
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
    const title = el('span', 'turn-title', '任务执行');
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

  function addThoughtCard(turn, event) {
    addThoughtText(turn, event.data?.content || '', event.elapsed_s);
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
    if (text.length < 600) details.open = true;
    wrap.append(details);
    turn.timeline.append(wrap);
  }

  function addActionCard(turn, event) {
    const data = event.data || {};
    const tool = normalizeTool(data.tool);
    const isCalc = tool === 'calculate';

    const thought = extractThought(data.raw);
    if (thought) addThoughtText(turn, thought, event.elapsed_s);

    const wrap = el('div', 'event running');
    const card = el('div', 'card running');
    const head = el('div', 'card-head');
    const badges = el('span', 'badge-group');
    badges.append(el('span', `proto-badge ${isCalc ? 'fc' : 'cli'}`, isCalc ? 'FUNCTION CALL' : 'CLI'));
    badges.append(el('span', 'proto-badge ghost', 'ACTION'));
    head.append(badges, el('span', 'tool-name', toolLabel(tool)));

    const timeTag = el('span', 'time-tag', '等待返回');
    head.append(el('span', 'step-tag', `STEP ${event.step ?? '—'}`), timeTag);

    const body = el('div', 'card-body');
    body.append(renderArguments(data.arguments));

    if (!isCalc) {
      body.append(el('div', 'hint', '执行方式：独立 Python CLI 子进程，stdout 返回 JSON。'));
    }

    const pending = el('div', 'pending');
    pending.append(el('span', 'spinner'), document.createTextNode(' 正在执行工具，等待结果…'));
    body.append(pending);

    card.append(head, body);
    wrap.append(card);
    turn.timeline.append(wrap);

    const pendingEntry = { wrap, card, body, timeTag, tool, step: event.step };
    const list = turn.pending.get(event.step) || [];
    list.push(pendingEntry);
    turn.pending.set(event.step, list);
  }

  function addObservation(turn, event) {
    const list = turn.pending.get(event.step) || [];
    const pending = list.shift();

    if (pending) {
      pending.wrap.classList.remove('running');
      pending.wrap.classList.add('done');
      pending.card.classList.remove('running');
      pending.timeTag.textContent = fmtSec(event.elapsed_s);

      const pendingRow = pending.body.querySelector('.pending');
      if (pendingRow) pendingRow.remove();

      const block = el('div', 'result-block');
      renderResult(event.data?.result, block);
      pending.body.append(block);
    } else {
      // 没有匹配到 action 时也把结果展示出来，避免信息丢失
      addCompletedCard(turn, normalizeTool(event.data?.tool), {}, event.data?.result, {
        step: event.step,
        elapsed: event.elapsed_s,
        protocol: 'cli',
      });
    }

    turn.toolCalls += 1;
  }

  function addToolCallCard(turn, event) {
    const data = event.data || {};
    const tool = normalizeTool(data.tool);
    addCompletedCard(turn, tool, data.arguments || {}, data.result, {
      step: event.step,
      elapsed: event.elapsed_s,
      protocol: data.protocol || 'function_calling',
    });
    turn.toolCalls += 1;
  }

  function addCompletedCard(turn, tool, args, result, meta) {
    const wrap = el('div', 'event done');
    const card = el('div', 'card');
    const head = el('div', 'card-head');
    const badges = el('span', 'badge-group');

    if (tool === 'calculate') {
      badges.append(el('span', 'proto-badge fc', 'FUNCTION CALLING'));
    } else if (tool === 'text_similarity') {
      badges.append(el('span', 'proto-badge fc', 'FUNCTION CALL'));
      badges.append(el('span', 'proto-badge cli', 'CLI'));
    } else {
      badges.append(el('span', 'proto-badge ghost', 'TOOL'));
    }
    head.append(badges, el('span', 'tool-name', toolLabel(tool)));
    head.append(
      el('span', 'step-tag', `STEP ${meta.step ?? '—'}`),
      el('span', 'time-tag', fmtSec(meta.elapsed)),
    );

    const body = el('div', 'card-body');
    body.append(renderArguments(args));

    if (tool === 'text_similarity' && meta.protocol === 'function_calling') {
      body.append(el('div', 'hint', '模型发起原生 function call，但该工具仍由 CLI 子进程执行。'));
    }

    const block = el('div', 'result-block');
    renderResult(result, block);
    body.append(block);

    card.append(head, body);
    wrap.append(card);
    turn.timeline.append(wrap);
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
    const data = turn.done || {};
    const steps = data.steps || turn.lastStep || '?';
    const elapsed = typeof data.elapsed_s === 'number'
      ? data.elapsed_s
      : (performance.now() - turn.started) / 1000;
    turn.meta.textContent = `${steps} 轮 · ${turn.toolCalls} 次工具调用 · ${fmtSec(elapsed)}`;
    if (turn.error) {
      setStatus('出错', 'error');
    } else {
      setStatus('就绪', 'idle');
    }
  }

  function updateTurnMeta(turn) {
    const data = turn.done || {};
    const steps = data.steps || turn.lastStep || '?';
    const elapsed = typeof data.elapsed_s === 'number'
      ? data.elapsed_s
      : (performance.now() - turn.started) / 1000;
    turn.meta.textContent = `${steps} 轮 · ${turn.toolCalls} 次工具调用 · ${fmtSec(elapsed)}`;
  }

  function clearPending(turn) {
    for (const list of turn.pending.values()) {
      for (const pending of list) {
        pending.wrap.classList.remove('running');
        pending.wrap.classList.add('error');
        pending.card.classList.remove('running');
        const row = pending.body.querySelector('.pending');
        if (row) {
          row.className = 'error-text';
          row.textContent = '工具没有返回结果（agent 已结束）。';
        }
      }
    }
    turn.pending.clear();
  }

  // ───────────────────────── 结果渲染 ───────────────────────────────────
  function renderResult(result, container) {
    if (!result || typeof result !== 'object') {
      container.append(el('div', 'error-text', '工具没有返回有效结果。'));
      return;
    }

    if (result.ok === false) {
      container.append(el('div', 'error-text', result.error || '工具执行失败。'));
      if (result.cli_command) container.append(commandLine(result.cli_command));
      container.append(rawJson(result));
      return;
    }

    if (Array.isArray(result.results) && result.consensus) {
      renderAllResult(result, container);
      return;
    }

    if (result.tool === 'calculate' || result.result_text !== undefined) {
      renderCalcResult(result, container);
      return;
    }

    renderSimilarityResult(result, container);
  }

  function renderSimilarityResult(result, container) {
    const yes = result.similar === true;
    const row = el('div', 'verdict-row');
    row.append(el('span', `verdict ${yes ? 'yes' : 'no'}`,
      result.verdict || (yes ? '相似（重复）' : '不相似（不重复）')));

    if (typeof result.score === 'number') {
      row.append(el('span', 'score', `score ${fmtScore(result.score)}`));
    }
    if (typeof result.threshold === 'number') {
      row.append(el('span', 'score', `threshold ${fmtScore(result.threshold)}`));
    }
    container.append(row);

    if (typeof result.score === 'number' && typeof result.threshold === 'number'
      && result.score_kind !== 'label') {
      const meter = el('div', 'meter');
      const fill = el('div', 'meter-fill');
      fill.style.width = `${clamp(result.score * 100, 0, 100).toFixed(1)}%`;
      const marker = el('div', 'meter-threshold');
      marker.style.left = `${clamp(result.threshold * 100, 0, 100).toFixed(1)}%`;
      meter.append(fill, marker);
      container.append(meter);
    }

    const kv = el('div', 'kv');
    kv.append(kvItem('method', result.method_label || result.method || '—'));
    if (result.elapsed_ms !== undefined) kv.append(kvItem('elapsed', fmtMs(result.elapsed_ms)));
    if (result.extra?.device) kv.append(kvItem('device', result.extra.device));
    if (result.transport) kv.append(kvItem('transport', result.transport));
    if (result.exit_code !== undefined) kv.append(kvItem('exit_code', result.exit_code));
    if (result.threshold_source) kv.append(kvItem('threshold_source', result.threshold_source));
    if (kv.children.length) container.append(kv);

    if (result.cli_command) container.append(commandLine(result.cli_command));
    container.append(rawJson(result));
  }

  function renderAllResult(result, container) {
    const consensus = result.consensus || {};
    const yes = consensus.similar === true;
    const row = el('div', 'verdict-row');
    row.append(el('span', `verdict ${yes ? 'yes' : 'no'}`,
      consensus.verdict || (yes ? '相似（重复）' : '不相似（不重复）')));
    row.append(el('span', 'score', `votes ${consensus.votes ?? '—'}/${consensus.n_methods ?? '—'}`));
    if (typeof consensus.agreement === 'number') {
      row.append(el('span', 'score', `agreement ${(consensus.agreement * 100).toFixed(0)}%`));
    }
    container.append(row);

    const list = el('div', 'method-list');
    for (const item of result.results || []) {
      const line = el('div', 'method-row');
      line.append(el('span', 'method-name', item.method_label || item.method || '—'));
      if (item.ok) {
        line.append(el('span', 'method-score',
          `${fmtScore(item.score)} / ${fmtScore(item.threshold)}`));
        line.append(el('span', `method-verdict ${item.similar ? 'yes' : 'no'}`,
          item.similar ? '相似' : '不相似'));
      } else {
        line.append(el('span', 'method-score', '—'));
        line.append(el('span', 'method-verdict no', '失败'));
      }
      list.append(line);
    }
    container.append(list);
    container.append(rawJson(result));
  }

  function renderCalcResult(result, container) {
    const calc = el('div', 'calc');
    calc.append(el('code', null, result.expression || ''));
    calc.append(el('span', 'eq', '='));
    calc.append(el('strong', null,
      result.result_text !== undefined ? String(result.result_text) : String(result.result ?? '?')));
    container.append(calc);

    const kv = el('div', 'kv');
    kv.append(kvItem('tool', 'calculate'));
    if (result.transport) kv.append(kvItem('transport', result.transport));
    if (result.elapsed_s !== undefined) kv.append(kvItem('elapsed', fmtSec(result.elapsed_s)));
    container.append(kv);
    container.append(rawJson(result));
  }

  function renderArguments(args) {
    const dl = el('dl', 'args');
    if (!args || typeof args !== 'object' || Array.isArray(args)) {
      dl.append(el('dt', null, 'args'), el('dd', null, String(args ?? '—')));
      return dl;
    }
    const entries = Object.entries(args);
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

  function commandLine(command) {
    const details = el('details', 'raw');
    details.append(
      el('summary', null, '实际 CLI 命令'),
      el('pre', null, command),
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

  // ───────────────────────── 小工具 ─────────────────────────────────────
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function normalizeTool(tool) {
    return String(tool || '')
      .trim()
      .toLowerCase()
      .replace(/-/g, '_')
      .replace(/^similarity$/, 'text_similarity')
      .replace(/^dedup$/, 'text_similarity')
      .replace(/^text_dedup$/, 'text_similarity');
  }

  function toolLabel(tool) {
    if (tool === 'text_similarity') return 'text_similarity · 文本相似度';
    if (tool === 'calculate') return 'calculate · 算术计算器';
    return tool || 'unknown';
  }

  function prettyTool(tool) {
    if (tool === 'text_similarity') return '文本相似度工具';
    if (tool === 'calculate') return '计算器';
    return tool || '工具';
  }

  function fmtScore(value) {
    if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
    return String(Number(value.toFixed(6)));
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

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  function isNearBottom() {
    return els.messages.scrollHeight - els.messages.scrollTop - els.messages.clientHeight < 160;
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

  function extractThought(raw) {
    const text = String(raw || '');
    if (!text) return '';
    const match = text.match(/Thought\s*[:：]\s*([\s\S]*?)(?=\n\s*Action\s*[:：]|$)/i);
    return match ? match[1].trim() : '';
  }

  function renderMarkdown(text) {
    let html = escapeHtml(text);
    html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/`([^`\n]+)`/g, '<code>$1</code>');
    return html;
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
    els.convSub.textContent = '输入任意任务，观察 Agent 如何选择工具';
    els.input.value = '';
    autoResize();
    setStatus('就绪', 'idle');
    els.input.focus();
  }
})();
