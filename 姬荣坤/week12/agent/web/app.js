/* ==========================================================================
   Week12 主 Agent + subagent 工具 —— 前端逻辑
   - 消费 /api/chat 的 NDJSON 流
    - 展示自动检索、search_knowledge / parse_pptx / subagent 工具调用与结果
   - 支持按页查看原图、完整内容、Markdown 最终答案
   ========================================================================== */
(() => {
  'use strict';

  const $ = (selector) => document.querySelector(selector);
  const FALLBACK_MODELS = ['deepseek-flash'];
  const FALLBACK_EXAMPLES = [
    '这份课件主要讲了什么？',
    '窗口越大，记住的信息就一定越多吗？',
    '什么是认知漂移？',
    '为什么同一问题两次回答会不一样？',
    '有损压缩的代价是什么？',
    'KV cache 为什么能复用？图中第 2 轮命中了多少 token？',
    '渐进式披露是什么？它和全量注入有什么区别？',
    '怎么判断该用无损压缩还是有损压缩？',
    '评价一个记忆系统只看哪三件事？',
    '长期记忆存在哪里？Markdown 和 SQLite 冲突时以谁为准？',
  ];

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
    autoTopK: null,
    topK: null,
    maxSubagents: null,
    clearBtn: null,
    keyWarning: null,
    statusPill: null,
    statusText: null,
    modelBadge: null,
    retrievalBadge: null,
    convTitle: null,
    convSub: null,
    exampleList: null,
    kbInfo: null,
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

  const SETTINGS_KEY = 'week12-subagent-agent-settings-v1';

  document.addEventListener('DOMContentLoaded', init);

  async function init() {
    cacheElements();
    bindEvents();
    renderExamples(FALLBACK_EXAMPLES);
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
    els.autoTopK = $('#autoTopK');
    els.topK = $('#topK');
    els.maxSubagents = $('#maxSubagents');
    els.clearBtn = $('#clearBtn');
    els.keyWarning = $('#keyWarning');
    els.statusPill = $('#statusPill');
    els.statusText = $('#statusText');
    els.modelBadge = $('#modelBadge');
    els.retrievalBadge = $('#retrievalBadge');
    els.convTitle = $('#convTitle');
    els.convSub = $('#convSub');
    els.exampleList = $('#exampleList');
    els.kbInfo = $('#kbInfo');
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
    els.autoTopK.addEventListener('change', saveSettings);
    els.topK.addEventListener('change', saveSettings);
    els.maxSubagents.addEventListener('change', saveSettings);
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
      if (meta.default_top_k) els.topK.value = String(meta.default_top_k);
      if (meta.default_auto_top_k !== undefined) {
        els.autoTopK.value = String(meta.default_auto_top_k);
      }
      if (meta.default_max_subagents !== undefined) {
        els.maxSubagents.value = String(meta.default_max_subagents);
      }
      renderExamples(Array.isArray(meta.examples) && meta.examples.length
        ? meta.examples
        : FALLBACK_EXAMPLES);
      renderSubagentExample(meta);
      renderKbInfo(meta.kb, meta);

      const warnings = [];
      if (!meta.api_key_configured) {
        warnings.push('未检测到 DEEPSEEK_API_KEY，发送问题会失败。请在环境变量中配置后重启服务。');
      }
      if (meta.tool_ready === false) {
        warnings.push(`知识库工具加载失败：${meta.tool_error || '未知错误'}`);
      }
      if (!meta.kb || !meta.kb.ok) {
        warnings.push(`知识库不可用：${(meta.kb && meta.kb.error) || '请先运行 python rag/ingest.py'}`);
      }
      if (meta.kb && meta.kb.ok && !meta.kb.biencoder_ready) {
        warnings.push(`BiEncoder 未就绪：${meta.kb.biencoder_error || '请重新运行 python rag/ingest.py'}`);
      }
      if (els.retrievalBadge) {
        els.retrievalBadge.textContent =
          meta.kb && meta.kb.retrieval === 'bm25+biencoder'
            ? 'BM25 + BiEncoder'
            : 'BM25';
      }
      if (warnings.length) showWarning(warnings.join('\n'));
      updateConvSubtitle();
    } catch (error) {
      showWarning(`无法连接后端 /api/meta：${error.message}。请确认 agent\\web_app.py 已启动。`);
      populateModels(FALLBACK_MODELS, FALLBACK_MODELS[0]);
      renderKbInfo(null, null);
    }
  }

  function populateModels(models, defaultModel) {
    els.modelSelect.innerHTML = '';
    const list = Array.isArray(models) && models.length ? models : FALLBACK_MODELS;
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

  function updateConvSubtitle() {
    const kb = state.meta && state.meta.kb;
    if (kb && kb.ok) {
      els.convSub.textContent =
        `${kb.slides || kb.slide_count || 0} 页主知识库 · BM25 + BiEncoder · PPTX 解析 · 最多 3 个并行子agent`;
    } else {
      els.convSub.textContent = '基于《记忆与技能》课件回答，每个结论标注页码';
    }
  }

  function restoreSettings() {
    try {
      const raw = localStorage.getItem(SETTINGS_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (saved.model && [...els.modelSelect.options].some((o) => o.value === saved.model)) {
        els.modelSelect.value = saved.model;
      }
      if (saved.maxSteps !== undefined) {
        els.maxSteps.value = String(intSetting(saved.maxSteps, 8, 1, 16));
      }
      if (saved.autoTopK !== undefined) {
        els.autoTopK.value = String(intSetting(saved.autoTopK, 10, 0, 10));
      }
      if (saved.topK !== undefined) {
        els.topK.value = String(intSetting(saved.topK, 10, 1, 10));
      }
      if (saved.maxSubagents !== undefined) {
        els.maxSubagents.value = String(intSetting(saved.maxSubagents, 3, 0, 3));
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
        autoTopK: els.autoTopK.value,
        topK: els.topK.value,
        maxSubagents: els.maxSubagents.value,
      }));
    } catch (_) {
      /* ignore */
    }
  }

  // ───────────────────────── 知识库概况 ──────────────────────────────────
  function renderKbInfo(kb, meta) {
    els.kbInfo.innerHTML = '';
    if (!kb || kb.ok === false) {
      const message = kb && kb.error
        ? kb.error
        : '尚未加载索引。请先运行 python rag/ingest.py。';
      els.kbInfo.append(el('div', 'kb-meta kb-warn', message));
      return;
    }
    const slides = Number(kb.slides || kb.slide_count || 0);
    const captions = Number(kb.caption_count || 0);
    const images = Number(kb.image_count || 0);
    const vectorReady = Boolean(kb.biencoder_ready);
    const embeddingModel = kb.embedding_model
      || (kb.biencoder && kb.biencoder.model_name)
      || 'Qwen3-Embedding-0.6B';
    const embeddingDim = kb.embedding_dimension
      || (kb.biencoder && kb.biencoder.dimension)
      || '—';
    els.kbInfo.append(
      el('div', 'kb-title', kb.title ? `《${kb.title}》` : '记忆与技能'),
      el('div', 'kb-meta', `一条 chunk = 一页；含文字、表格、备注与图片说明`),
    );
    const stats = el('div', 'kb-stats');
    stats.append(
      kbStat('页数 / chunks', slides || '—'),
      kbStat('页面图片', images || '—'),
      kbStat('画面说明', `${captions}/${slides || '—'}`),
      kbStat('索引时间', shortTime(kb.indexed_at)),
    );
    els.kbInfo.append(stats);

    const healthy = captions >= slides && images >= slides;
    els.kbInfo.append(el(
      'div',
      `kb-meta ${healthy ? 'kb-ok' : 'kb-warn'}`,
      healthy
        ? `图文索引完整 · 渲染 ${kb.render_mode || '未知'}`
        : '图文索引不完整：部分页面可能只有文字。',
    ));
    if (kb.vision_model) {
      els.kbInfo.append(el('div', 'kb-meta', `画面理解模型：${kb.vision_model}`));
    }
    els.kbInfo.append(el(
      'div',
      'kb-meta',
      kb.retrieval === 'bm25+biencoder'
        ? '检索：BM25 + BiEncoder 各 top10 → RRF 融合'
        : '检索：BM25（向量检索未启用）',
    ));
    els.kbInfo.append(el(
      'div',
      `kb-meta ${vectorReady ? 'kb-ok' : 'kb-warn'}`,
      vectorReady
        ? `向量：${embeddingModel} · ${embeddingDim}d · 本地模型`
        : `BiEncoder 未就绪：${kb.biencoder_error || '请重新构建向量索引'}`,
    ));
    if (meta && meta.tool_ready === false) {
      els.kbInfo.append(el('div', 'kb-meta kb-warn', `工具：${meta.tool_error || '加载失败'}`));
    } else {
      els.kbInfo.append(el(
        'div',
        'kb-meta',
        '工具：search_knowledge / parse_pptx / subagent',
      ));
    }
  }

  function kbStat(label, value) {
    const box = el('div', 'kb-stat');
    box.append(el('b', null, String(value)), el('span', null, label));
    return box;
  }

  function shortTime(value) {
    if (!value) return '未知';
    const text = String(value);
    return text.length >= 16 ? `${text.slice(5, 10)} ${text.slice(11, 16)}` : text.slice(0, 10);
  }

  // ───────────────────────── 示例 / 输入 ────────────────────────────────
  function renderExamples(examples) {
    els.exampleList.innerHTML = '';
    for (const text of examples) {
      const button = el('button', 'example', text);
      button.type = 'button';
      button.addEventListener('click', () => {
        els.input.value = text;
        autoResize();
        els.input.focus();
      });
      els.exampleList.append(button);
    }
  }

  function renderSubagentExample(meta) {
    const example = meta && meta.subagent && meta.subagent.example;
    if (!example) return;
    const button = el('button', 'example example-subagent', '对比实验：主agent + 3 个并行子agent');
    button.type = 'button';
    button.title = example;
    button.addEventListener('click', () => {
      els.input.value = example;
      autoResize();
      els.input.focus();
    });
    els.exampleList.append(button);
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
    setStatus('准备检索…', 'running');
    els.welcome.classList.add('hidden');
    state.turnSeq += 1;
    els.convTitle.textContent = `问题 #${state.turnSeq}`;
    els.convSub.textContent = text.length > 64 ? `${text.slice(0, 64)}…` : text;

    addUserMessage(text);
    const turn = createTurn();
    state.currentTurn = turn;

    const maxSteps = parseInt(els.maxSteps.value, 10);
    const topK = parseInt(els.topK.value, 10);
    const autoTopK = parseInt(els.autoTopK.value, 10);
    const maxSubagents = parseInt(els.maxSubagents.value, 10);
    const payload = {
      message: text,
      model: els.modelSelect.value || null,
      max_steps: clamp(Number.isFinite(maxSteps) ? maxSteps : 8, 1, 16),
      top_k: clamp(Number.isFinite(topK) ? topK : 10, 1, 10),
      auto_top_k: clamp(Number.isFinite(autoTopK) ? autoTopK : 10, 0, 10),
      max_subagents: clamp(Number.isFinite(maxSubagents) ? maxSubagents : 3, 0, 3),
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
      addErrorCard(turn, error && error.message ? error.message : String(error));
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
        setStatus(event.data && event.data.auto_retrieve ? '自动检索课件…' : '思考中…', 'running');
        if (event.data && event.data.model) {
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

      case 'retrieval':
        setStatus('自动检索课件…', 'running');
        addAutoRetrievalCard(turn, event);
        break;

      case 'model':
        addThoughtText(turn, (event.data && (event.data.content || event.data.reasoning)) || '', event.elapsed_s);
        setStatus('思考中…', 'running');
        break;

      case 'tool_start':
        setStatus(toolStatus((event.data && event.data.tool) || 'tool', 'start'), 'running');
        addToolStartCard(turn, event);
        break;

      case 'tool_result':
        setStatus(toolStatus((event.data && event.data.tool) || 'tool', 'done'), 'running');
        addToolResult(turn, event);
        break;

      case 'final':
        setStatus('整理答案…', 'running');
        addFinalCard(turn, event);
        scrollToBottom(true);
        break;

      case 'error':
        setStatus('出错', 'error');
        addErrorCard(turn, (event.data && event.data.message) || '未知错误');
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
    const title = el('span', 'turn-title', '资料问答');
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
      autoCount: 0,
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
    if (tool === 'search_knowledge') return 'search_knowledge · 本地混合检索';
    if (tool === 'parse_pptx') return 'parse_pptx · 解析本地课件';
    if (tool === 'subagent') return 'subagent · 独立子agent（可并行）';
    return tool || 'unknown';
  }

  function toolStatus(tool, phase) {
    if (tool === 'parse_pptx') return phase === 'start' ? '解析 PPTX 文本…' : '处理解析结果…';
    if (tool === 'subagent') {
      return phase === 'start' ? '子agent工作中…' : '子agent已返回，继续思考…';
    }
    return phase === 'start' ? '检索课件页…' : '处理课件资料…';
  }

  function toolHint(tool) {
    if (tool === 'parse_pptx') {
      return '本地 python-pptx 解析 · 返回文字/表格/备注 · 不调用模型';
    }
    if (tool === 'subagent') {
      return '同轮多个调用并行 · 独立新对话 · 只有 parse_pptx · 不能再派生 · 只回最终结论';
    }
    return '本地 BM25 + Qwen3-Embedding · 两路 top10 → RRF · 结果按页码引用';
  }

  function toolPendingText(tool) {
    if (tool === 'parse_pptx') return ' 正在解析 PPTX…';
    if (tool === 'subagent') return ' 子agent正在独立解析…';
    return ' 正在检索课件页…';
  }

  function normalizeTool(tool) {
    return String(tool || '').trim().toLowerCase().replace(/-/g, '_');
  }

  function toolCardKey(event) {
    const data = event.data || {};
    return data.call_id || `step-${event.step ?? 0}`;
  }

  // ───────────────────────── 自动检索卡片 ────────────────────────────────
  function addAutoRetrievalCard(turn, event) {
    const data = event.data || {};
    const results = Array.isArray(data.results) ? data.results : [];
    turn.autoCount = results.length;
    const wrap = el('div', 'event done');
    const card = el('div', 'card auto-card');
    const head = el('div', 'card-head');
    const badges = el('span', 'badge-group');
    badges.append(el('span', 'proto-badge auto', 'AUTO RETRIEVE'));
    if (data.retrieval === 'bm25+biencoder') {
      badges.append(el('span', 'proto-badge hybrid', 'HYBRID'));
    }
    head.append(
      badges,
      el('span', 'tool-name', '自动检索课件'),
      el('span', 'step-tag', results.length ? `TOP ${results.length}` : 'NO HIT'),
      el('span', 'time-tag', fmtSec(event.elapsed_s)),
    );
    const body = el('div', 'card-body');
    const kv = el('div', 'kv');
    kv.append(kvItem('query', data.query || '—'));
    kv.append(kvItem('hits', results.length));
    if (data.total_slides !== undefined) kv.append(kvItem('pages', data.total_slides));
    if (data.retrieval) kv.append(kvItem('retrieval', data.retrieval));
    if (data.fusion && data.fusion.method) {
      kv.append(kvItem('fusion', `${data.fusion.method} k=${data.fusion.k ?? 60}`));
    }
    body.append(kv);
    if (data.retrieval === 'bm25+biencoder') {
      body.append(renderRetrievalSummary(data));
    }
    body.append(el(
      'p',
      'auto-note',
      '两路各召回 top10，RRF 融合后取最相关的页；文字、表格、备注和图片说明已自动注入本轮上下文。',
    ));
    if (data.warning) {
      body.append(el('div', 'hint bad', data.warning));
    }
    const routes = renderRouteDetails(data);
    if (routes) body.append(routes);

    if (!results.length) {
      body.append(el('div', 'hint bad', data.hint || '没有检索到相关页。'));
      card.append(head, body);
      wrap.append(card);
      turn.timeline.append(wrap);
      return;
    }
    const list = el('div', 'slide-results');
    for (const item of results) {
      list.append(renderSlideItem(item, { compact: true }));
    }
    const resultDetails = el('details', 'slide-extra');
    resultDetails.append(
      el('summary', null, `展开自动召回结果（${results.length} 页）`),
      list,
    );
    body.append(resultDetails);
    card.append(head, body);
    wrap.append(card);
    turn.timeline.append(wrap);
  }

  // ───────────────────────── 工具调用卡片 ────────────────────────────────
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
    body.append(el('div', 'hint', toolHint(tool)));

    const pending = el('div', 'pending');
    pending.append(el('span', 'spinner'), document.createTextNode(toolPendingText(tool)));
    body.append(pending);

    card.append(head, body);
    wrap.append(card);
    turn.timeline.append(wrap);

    turn.pending.set(toolCardKey(event), {
      wrap, card, body, head, badges, timeTag, tool, result: null,
    });
  }

  function addToolResult(turn, event) {
    const data = event.data || {};
    const key = toolCardKey(event);
    const pending = turn.pending.get(key);

    if (pending) {
      fillToolCard(pending, data, event.elapsed_s);
      turn.pending.delete(key);
    } else {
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
    if (result.mode === 'search') group.append(el('span', 'proto-badge search', 'SEARCH'));
    if (result.mode === 'search' && result.retrieval === 'bm25+biencoder') {
      group.append(el('span', 'proto-badge hybrid', 'HYBRID'));
    }
    if (result.mode === 'slide') group.append(el('span', 'proto-badge fetch', 'SLIDE'));
    if (result.mode === 'outline') group.append(el('span', 'proto-badge mode', 'OUTLINE'));
    if (result.mode === 'parse') group.append(el('span', 'proto-badge parse', 'PARSE'));
    if (result.mode === 'subagent') {
      group.append(el('span', 'proto-badge subagent', 'SUBAGENT'));
    }
  }

  // ───────────────────────── 工具结果渲染 ────────────────────────────────
  function renderToolResult(result, container) {
    if (!result || typeof result !== 'object') {
      container.append(el('div', 'error-text', '工具没有返回有效结果。'));
      return;
    }
    if (result.ok === false) {
      container.append(el('div', 'error-text', result.error || '知识库工具执行失败。'));
      container.append(rawJson(result));
      return;
    }
    if (result.mode === 'slide') {
      const single = result.result || {};
      const kv = el('div', 'kv');
      kv.append(
        kvItem('slide', result.slide || single.slide || '—'),
        kvItem('pages', result.total_slides ?? '—'),
      );
      if (result.elapsed_ms !== undefined) kv.append(kvItem('elapsed', fmtMs(result.elapsed_ms)));
      container.append(kv);
      const list = el('div', 'slide-results');
      list.append(renderSlideItem(single, {}));
      container.append(list);
      container.append(rawJson(result));
      return;
    }
    if (result.mode === 'outline') {
      container.append(renderOutline(result.outline || []));
      container.append(rawJson(result));
      return;
    }
    if (result.mode === 'search') {
      renderSearchResult(result, container);
      return;
    }
    if (result.mode === 'parse') {
      renderParseResult(result, container);
      return;
    }
    if (result.mode === 'subagent') {
      renderSubagentResult(result, container);
      return;
    }
    container.append(el('div', 'hint bad', `未知结果模式：${result.mode || '—'}`));
    container.append(rawJson(result));
  }

  function renderRetrievalSummary(data) {
    const wrap = el('div', 'retrieval-summary');
    const per = data.recall_per_route ?? 10;
    const bm25 = data.bm25 || {};
    const biencoder = data.biencoder || {};
    const fusion = data.fusion || {};
    wrap.append(
      retrievalPill('BM25', `top${per} · ${bm25.candidates ?? '—'} 候选`),
      retrievalPill(
        'BiEncoder',
        `${biencoder.model_name || 'Qwen3-Embedding'} · top${per}`,
      ),
      retrievalPill(
        'Fusion',
        `RRF k=${fusion.k ?? 60} · ${fusion.candidate_count ?? '—'} 页 → 取 ${data.count ?? '—'}`,
      ),
    );
    return wrap;
  }

  function retrievalPill(label, value) {
    const pill = el('span', 'retrieval-pill');
    pill.append(el('b', null, `${label} `), document.createTextNode(String(value)));
    return pill;
  }

  function renderRouteDetails(data) {
    const routes = data.routes || {};
    const bm25 = Array.isArray(routes.bm25) ? routes.bm25 : [];
    const biencoder = Array.isArray(routes.biencoder) ? routes.biencoder : [];
    if (!bm25.length && !biencoder.length) return null;
    const details = el('details', 'slide-extra');
    details.append(el(
      'summary',
      null,
      `查看两路各自 top10（BM25 ${bm25.length} 页 · BiEncoder ${biencoder.length} 页）`,
    ));
    const grid = el('div', 'route-grid');
    grid.append(
      routeBlock('BM25', bm25, `${data.bm25 ? '关键词得分' : '词法召回'}`),
      routeBlock('BiEncoder', biencoder, '余弦相似度'),
    );
    details.append(grid);
    if (data.fusion) {
      const line = el('div', 'fusion-line');
      line.append(
        el('b', null, '融合：'),
        document.createTextNode(
          `${data.fusion.method || 'rrf'}（k=${data.fusion.k ?? 60}），`
          + `两路共 ${data.fusion.candidate_count ?? '—'} 个唯一候选页；`
          + '按 “1/(k+名次)” 相加后取最终结果。',
        ),
      );
      details.append(line);
    }
    return details;
  }

  function routeBlock(title, items, subtitle) {
    const block = el('div', 'route-block');
    const head = el('div', 'route-title');
    head.append(el('span', null, title), el('small', null, subtitle));
    block.append(head);
    const list = el('ul', 'route-list');
    for (const item of items) {
      const row = el('li', 'route-row');
      row.append(
        el('span', 'route-rank', `#${item.rank}`),
        el('span', 'route-page', `P${item.slide}`),
        el('span', 'route-name', item.title || '（无标题）'),
        el('span', 'route-score', formatRouteScore(item.score)),
      );
      list.append(row);
    }
    block.append(list);
    return block;
  }

  function formatRouteScore(value) {
    if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
    return value >= 1 ? value.toFixed(2) : value.toFixed(3);
  }

  function fileBaseName(path) {
    return String(path || '').split(/[\\/]/).pop() || '—';
  }

  function renderParseResult(result, container) {
    const kv = el('div', 'kv');
    kv.append(
      kvItem('file', fileBaseName(result.pptx_path)),
      kvItem('title', result.title || '—'),
      kvItem('slides', result.slide_count ?? '—'),
      kvItem('view', result.parse_mode || '—'),
      kvItem('elapsed', fmtMs(result.elapsed_ms)),
    );
    if (result.content_chars !== undefined) {
      kv.append(kvItem('chars', result.content_chars));
    }
    container.append(kv);
    if (result.notice) {
      container.append(el('div', 'hint', result.notice));
    }
    if (Array.isArray(result.outline) && result.outline.length) {
      const details = el('details', 'slide-extra');
      details.append(
        el('summary', null, `章节目录（${result.outline.length} 页）`),
        renderOutline(result.outline),
      );
      details.open = result.parse_mode === 'outline';
      container.append(details);
    }
    if (result.content) {
      const details = el('details', 'slide-extra');
      details.append(
        el('summary', null, `查看解析到的完整文字（${result.content_chars ?? result.content.length} 字符）`),
        el('pre', null, result.content),
      );
      container.append(details);
    }
    container.append(rawJson(result));
  }

  function renderSubagentResult(result, container) {
    const usage = result.usage || {};
    const tokens = (usage.prompt || 0) + (usage.completion || 0);
    const kv = el('div', 'kv');
    kv.append(
      kvItem('id', result.subagent_id || '—'),
      kvItem('label', result.label || '—'),
      kvItem('steps', result.steps ?? 0),
      kvItem('tokens', tokens),
      kvItem('elapsed', fmtSec(result.elapsed_s)),
      kvItem('tools', Array.isArray(result.tools) ? result.tools.join(' / ') : '—'),
      kvItem('depth', `${result.depth ?? 1}/${result.max_depth ?? 1}`),
      kvItem('spawned', `${result.used ?? '—'}/${result.max_children ?? '—'}`),
      kvItem('remaining', result.remaining ?? '—'),
      kvItem('can_spawn_subagent', result.can_spawn_subagent ? 'yes' : 'no'),
    );
    container.append(kv);
    const box = el('div', 'subagent-box');
    box.append(
      el('div', 'hint', '交给子agent的任务（子agent看不到主对话）'),
      el('div', 'subagent-task', result.task || '—'),
    );
    const answer = el('div', 'subagent-answer');
    const body = el('div', 'final-body');
    body.innerHTML = renderMarkdown(result.answer || '（子agent没有返回文字）');
    answer.append(el('div', 'hint', '子agent最终结论'), body);
    box.append(answer);
    container.append(box);
    container.append(rawJson(result));
  }

  function renderSearchResult(result, container) {
    const kv = el('div', 'kv');
    kv.append(kvItem('query', result.query || '—'));
    kv.append(kvItem('hits', result.count ?? 0));
    if (result.total_slides !== undefined) kv.append(kvItem('pages', result.total_slides));
    if (result.elapsed_ms !== undefined) kv.append(kvItem('elapsed', fmtMs(result.elapsed_ms)));
    if (result.retrieval) kv.append(kvItem('retrieval', result.retrieval));
    if (result.fusion && result.fusion.method) {
      kv.append(kvItem('fusion', `${result.fusion.method} k=${result.fusion.k ?? 60}`));
    }
    if (result.fusion && result.fusion.candidate_count !== undefined) {
      kv.append(kvItem('candidates', result.fusion.candidate_count));
    }
    if (result.biencoder && typeof result.biencoder.query_ms === 'number') {
      kv.append(kvItem('bi-encoder', fmtMs(result.biencoder.query_ms)));
    }
    if (Array.isArray(result.matched_query_terms) && result.matched_query_terms.length) {
      kv.append(kvItem('terms', result.matched_query_terms.join(' / ')));
    }
    container.append(kv);
    if (result.retrieval === 'bm25+biencoder') {
      container.append(renderRetrievalSummary(result));
    }
    if (result.warning) {
      container.append(el('div', 'hint bad', result.warning));
    }
    const routes = renderRouteDetails(result);
    if (routes) container.append(routes);

    const results = Array.isArray(result.results) ? result.results : [];
    if (!results.length) {
      container.append(el('div', 'hint bad', result.hint || '没有找到相关页，可以换一个查询。'));
      container.append(rawJson(result));
      return;
    }
    const list = el('div', 'slide-results');
    for (const item of results) list.append(renderSlideItem(item, {}));
    container.append(list);
    container.append(rawJson(result));
  }

  function renderSlideItem(item, options) {
    const compact = Boolean(options && options.compact);
    const slide = item.slide ?? '—';
    const box = el('div', 'slide-result');
    const head = el('div', 'slide-result-head');
    head.append(
      el('span', 'page-pill', `PAGE ${slide}`),
      el('span', 'slide-result-title', item.title || '（无标题）'),
    );
    const scoreValue = typeof item.rrf_score === 'number' ? item.rrf_score : item.score;
    if (typeof scoreValue === 'number' && Number.isFinite(scoreValue)) {
      head.append(el('span', 'score-tag', `RRF ${scoreValue.toFixed(4)}`));
    }
    box.append(head);

    const meta = el('div', 'slide-result-meta');
    if (item.section) meta.append(el('span', null, item.section));
    if (Array.isArray(item.matched_terms) && item.matched_terms.length) {
      meta.append(el('span', null, `命中词：${item.matched_terms.slice(0, 6).join(' / ')}`));
    }
    if (item.content_chars) meta.append(el('span', null, `${item.content_chars} 字符`));
    if (item.has_table) meta.append(el('span', null, '含表格'));
    if (item.has_visual || item.image_caption) meta.append(el('span', null, '含画面说明'));
    const routeTags = el('span', 'route-hit-tags');
    if (item.bm25_rank !== null && item.bm25_rank !== undefined) {
      const tag = el('span', 'route-hit bm25', `BM25 #${item.bm25_rank}`);
      if (typeof item.bm25_score === 'number') tag.title = `BM25 原始分 ${item.bm25_score}`;
      routeTags.append(tag);
    }
    if (item.biencoder_rank !== null && item.biencoder_rank !== undefined) {
      const tag = el('span', 'route-hit biencoder', `BiEncoder #${item.biencoder_rank}`);
      if (typeof item.biencoder_score === 'number') {
        tag.title = `BiEncoder 余弦相似度 ${item.biencoder_score}`;
      }
      routeTags.append(tag);
    }
    if (routeTags.childNodes.length) meta.append(routeTags);
    box.append(meta);

    const layout = el('div', 'slide-layout');
    const main = el('div', 'slide-main');
    const snippet = item.snippet || '（本页没有摘要）';
    main.append(el('div', 'slide-snippet', snippet));

    if (!compact) {
      const details = el('details', 'slide-extra');
      details.append(
        el('summary', null, '查看本页完整内容（含表格 / 备注 / 画面说明）'),
        el('pre', null, item.content || '（本页没有内容）'),
      );
      main.append(details);
      if (item.notes) {
        const notes = el('div', 'slide-note');
        notes.append(el('b', null, '讲者备注：'), document.createTextNode(item.notes));
        main.append(notes);
      }
      if (item.image_caption) {
        const caption = el('div', 'slide-note');
        caption.append(el('b', null, '画面说明：'), document.createTextNode(item.image_caption));
        main.append(caption);
      }
    }
    layout.append(main);

    const imageUrl = item.image_url || `/media/slides/slide-${String(slide).padStart(2, '0')}.png`;
    const thumb = el('a', 'slide-thumb');
    thumb.href = imageUrl;
    thumb.target = '_blank';
    thumb.rel = 'noopener noreferrer';
    const img = document.createElement('img');
    img.src = imageUrl;
    img.alt = `第 ${slide} 页 PPT 图片`;
    img.loading = 'lazy';
    img.addEventListener('error', () => {
      img.style.opacity = '0.25';
    });
    thumb.append(img, el('div', 'slide-thumb-caption', `第 ${slide} 页 · 点击看原图`));
    layout.append(thumb);
    box.append(layout);
    return box;
  }

  function renderOutline(outline) {
    const body = el('div', 'outline-wrap');
    for (const item of outline) {
      const row = el('div', 'outline-row');
      row.append(el('b', null, String(item.slide).padStart(2, '0')), el('span', null, item.title || ''));
      body.append(row);
    }
    return body;
  }

  // ───────────────────────── 最终答案 / 错误 ────────────────────────────
  function addFinalCard(turn, event) {
    const answer = String((event.data && event.data.answer) || '').trim() || '（模型没有返回文字答案）';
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
    if (turn.error) setStatus('出错', 'error');
    else setStatus('就绪', 'idle');
  }

  function updateTurnMeta(turn) {
    const data = turn.done || {};
    const steps = data.steps || turn.toolCalls || 0;
    const elapsed = typeof data.elapsed_s === 'number'
      ? data.elapsed_s
      : (performance.now() - turn.started) / 1000;
    let text = `${steps} 次工具调用`;
    if (turn.autoCount) text += ` · 自动检索 ${turn.autoCount} 页`;
    text += ` · ${fmtSec(elapsed)}`;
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
    const entries = Object.entries(args).filter(([, value]) =>
      value !== undefined && value !== null && value !== '');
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

      if (trimmed.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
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

  function intSetting(value, fallback, min, max) {
    const parsed = parseInt(value, 10);
    return Number.isFinite(parsed) ? clamp(parsed, min, max) : fallback;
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
      showToast('当前问题还在运行，请等待完成后再清空。');
      return;
    }
    els.messages.querySelectorAll('.msg').forEach((node) => node.remove());
    state.history = [];
    state.turnSeq = 0;
    state.currentTurn = null;
    els.welcome.classList.remove('hidden');
    els.convTitle.textContent = '新问题';
    updateConvSubtitle();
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
      if (maxSteps) els.maxSteps.value = String(clamp(parseInt(maxSteps, 10) || 8, 1, 16));
      const topK = params.get('top_k');
      if (topK) els.topK.value = String(clamp(parseInt(topK, 10) || 10, 1, 10));
      const autoTopK = params.get('auto_top_k');
      if (autoTopK !== null) {
        els.autoTopK.value = String(intSetting(autoTopK, 10, 0, 10));
      }
      const maxSubagents = params.get('max_subagents');
      if (maxSubagents !== null) {
        els.maxSubagents.value = String(intSetting(maxSubagents, 3, 0, 3));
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
})();
