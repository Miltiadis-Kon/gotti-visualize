/* ==========================================================================
   KURISKOWIRE v3.0 — Client-Side Terminal, Charts & Animated Behavior Tree
   ========================================================================== */

const STATE = {
  ticker: "DEMO_LONG",
  strategy: "kurisko_quad",
  mode: "replay", // "replay" | "live_monitor" | "live_auto"
  tf: "1m",
  sessionDate: "auto",
  data: null,
  btNodes: [],
  btEdges: [],
  curBar: 37,
  playing: false,
  playTimer: null,
  ws: null,
  selectedNodeId: "selector",
  histTrades: [],
  histMetrics: null,
  histFilter: "ALL",
  histSearch: "",
  pendingJumpTime: null,
};

// Unreal-style Behavior Tree Blueprint Layout (normalized % coordinates x: 0..100, y: 0..100)
const BT_NODES = [
  { id: "root", num: 0, title: "ROOT: BAR TICK", role: "root", x: 50, y: 8, decorator: null },
  { id: "selector", num: 1, title: "ENGINE SELECTOR", role: "selector", x: 50, y: 22, decorator: "Priority Router" },

  // Branch 1: Manage Open Position (Col 1)
  { id: "manage", num: 2, title: "Manage Position", role: "sequence", x: 14, y: 42, decorator: "Open Position?" },
  { id: "stop_check", num: 3, title: "Hard/Trail Stop", role: "task", x: 14, y: 60, decorator: null },
  { id: "tp1_outside", num: 4, title: "TP1 Outside Ch", role: "task", x: 14, y: 76, decorator: null },
  { id: "runner_trail", num: 5, title: "Runner Trail", role: "task", x: 14, y: 91, decorator: null },

  // Branch 2: Holy Grail Quad Divergence (Col 2)
  { id: "holy_grail", num: 6, title: "Holy Grail Div", role: "sequence", x: 39, y: 42, decorator: "Channel R²≥0.35" },
  { id: "hg_stage1", num: 7, title: "S1: Quad <20/>80", role: "task", x: 39, y: 60, decorator: null },
  { id: "hg_stage2", num: 8, title: "S2: Bounce/Retest", role: "task", x: 39, y: 76, decorator: null },
  { id: "hg_stage3", num: 9, title: "S3: 9,3 Hook (2x)", role: "task", x: 39, y: 91, decorator: null },

  // Branch 3: 20/20 Trend Flags (Col 3)
  { id: "trend_flags", num: 10, title: "20/20 Flags", role: "sequence", x: 64, y: 42, decorator: "ADX(14) ≥ 20" },
  { id: "bull_flag", num: 11, title: "Bull Flag (SPY↑)", role: "task", x: 64, y: 62, decorator: null },
  { id: "bear_flag", num: 12, title: "Bear Flag (SPY↓)", role: "task", x: 64, y: 80, decorator: null },

  // Branch 4: Wait (Col 4)
  { id: "wait", num: 13, title: "Wait Next Bar", role: "task", x: 87, y: 42, decorator: null },
];

const BT_EDGES = [
  ["root", "selector"],
  ["selector", "manage"],
  ["selector", "holy_grail"],
  ["selector", "trend_flags"],
  ["selector", "wait"],
  ["manage", "stop_check"],
  ["stop_check", "tp1_outside"],
  ["tp1_outside", "runner_trail"],
  ["holy_grail", "hg_stage1"],
  ["hg_stage1", "hg_stage2"],
  ["hg_stage2", "hg_stage3"],
  ["trend_flags", "bull_flag"],
  ["bull_flag", "bear_flag"],
];

// ============================================================================
// TERMINAL API KEY — sent as X-API-Key on /api/live/* and as the first WS
// message for live streams. Prompted once, kept in localStorage, re-prompted on 401.
// ============================================================================

const API_KEY_STORAGE = "gterminal.apiKey";
let apiKeyDeclined = false;

function getApiKey(interactive) {
  let key = localStorage.getItem(API_KEY_STORAGE) || "";
  if (!key && interactive) {
    key = (window.prompt("G Terminal API key (TERMINAL_API_KEY in the root .env):") || "").trim();
    if (key) {
      localStorage.setItem(API_KEY_STORAGE, key);
      apiKeyDeclined = false;
    } else {
      apiKeyDeclined = true;
    }
  }
  return key;
}

function clearApiKey() {
  localStorage.removeItem(API_KEY_STORAGE);
}

function lockedResponse() {
  return new Response(JSON.stringify({ ok: false, locked: true, connected: false, error: "API key required", positions: [] }), {
    status: 401,
    headers: { "Content-Type": "application/json" },
  });
}

// fetch() with X-API-Key. On 401 the stored key is dropped and (if interactive) the user is asked again once.
async function authFetch(url, opts = {}, interactive = true) {
  for (let attempt = 0; attempt < 2; attempt++) {
    const key = getApiKey(interactive);
    if (!key) return lockedResponse();
    const res = await fetch(url, { ...opts, headers: { ...(opts.headers || {}), "X-API-Key": key } });
    if (res.status !== 401) return res;
    clearApiKey();
  }
  return lockedResponse();
}

// ============================================================================
// INIT & API LOADING
// ============================================================================

async function init() {
  const alchLink = document.getElementById("g-alchemist-link");
  if (alchLink) alchLink.href = `${location.protocol}//${location.hostname}:8507`;
  STATE.btNodes = BT_NODES;
  STATE.btEdges = BT_EDGES;
  bindControls();
  buildBehaviorTreeDOM();
  await Promise.all([loadStrategiesList(), loadTickersList(), refreshPaperAccount()]);
  await loadSession("DEMO_LONG", "1m", "auto");
  window.addEventListener("resize", () => renderAll());
}

async function loadStrategiesList() {
  const sel = document.getElementById("strategy-select");
  try {
    const res = await fetch("/api/strategies");
    const json = await res.json();
    sel.innerHTML = (json.strategies || [])
      .map((s) => `<option value="${s.id}">${s.short} — ${s.category}</option>`)
      .join("");
    sel.value = STATE.strategy;
    sel.addEventListener("change", () => {
      STATE.strategy = sel.value;
      stopPlayback();
      if (STATE.mode === "replay") {
        loadSession(STATE.ticker, STATE.tf, STATE.sessionDate);
      } else {
        connectLiveWebSocket();
      }
    });
  } catch (err) {
    console.error("Failed loading strategies:", err);
  }
}

async function refreshPaperAccount(interactive = false) {
  const el = document.getElementById("footer-paper-acct");
  try {
    const res = await authFetch("/api/live/account", {}, interactive && !apiKeyDeclined);
    const acct = await res.json();
    updateAccountBanner(acct);
  } catch (err) {
    if (el) el.textContent = "PAPER ACCT: OFFLINE";
  }
}

function updateAccountBanner(acct) {
  const el = document.getElementById("footer-paper-acct");
  if (!el) return;
  if (!acct || !acct.connected) {
    el.textContent = `PAPER ACCT: ${acct?.locked ? "LOCKED (API KEY)" : acct?.error || acct?.detail ? "DISCONNECTED" : "OFFLINE"}`;
    el.style.color = "var(--text-dim)";
    return;
  }
  const mkt = acct.market_open ? "MKT OPEN" : "MKT CLOSED";
  const sign = acct.day_pnl >= 0 ? "+" : "-";
  el.textContent = `ALPACA PAPER: $${acct.equity.toLocaleString("en-US", { minimumFractionDigits: 2 })} (${sign}$${Math.abs(acct.day_pnl).toFixed(2)}) • ${acct.positions.length} POS • ${mkt}`;
  el.style.color = acct.day_pnl >= 0 ? "var(--green)" : "var(--red)";
}

function setMode(newMode) {
  if (newMode === "live_auto") {
    const ok = window.confirm(
      "ARM ALPACA PAPER AUTO-TRADING?\n\nWhen armed, fresh strategy signals on live bars will automatically submit real Alpaca PAPER orders."
    );
    if (!ok) return;
    if (!getApiKey(true)) {
      alert("Auto-trade needs the G Terminal API key.");
      return;
    }
  } else if (newMode === "live_monitor" && !apiKeyDeclined) {
    getApiKey(true); // optional: unlocks paper-account telemetry in the live stream
  }
  STATE.mode = newMode;
  document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === newMode));
  const pill = document.getElementById("feed-status-pill");
  if (newMode === "replay") {
    disconnectLiveWebSocket();
    pill.innerHTML = `<span class="pulse-dot"></span> REPLAY`;
    pill.style.color = "var(--cyan)";
    loadSession(STATE.ticker, STATE.tf, STATE.sessionDate);
  } else {
    stopPlayback();
    pill.innerHTML = `<span class="pulse-dot"></span> ${newMode === "live_auto" ? "AUTO PAPER ARMED" : "LIVE STREAM"}`;
    pill.style.color = newMode === "live_auto" ? "var(--red)" : "var(--green)";
    connectLiveWebSocket();
  }
}

function disconnectLiveWebSocket() {
  if (STATE.ws) {
    try { STATE.ws.close(); } catch (_) {}
    STATE.ws = null;
  }
}

function connectLiveWebSocket() {
  disconnectLiveWebSocket();
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const autoTrade = STATE.mode === "live_auto" ? "true" : "false";
  const wsUrl = `${proto}//${window.location.host}/ws/live?ticker=${encodeURIComponent(STATE.ticker)}&strategy=${encodeURIComponent(STATE.strategy)}&tf=${encodeURIComponent(STATE.tf)}&auto_trade=${autoTrade}`;
  const pill = document.getElementById("pb-action-pill");
  pill.textContent = `CONNECTING LIVE ${STATE.ticker}...`;

  const ws = new WebSocket(wsUrl);
  STATE.ws = ws;
  ws.onopen = () => {
    // The key travels in the first message, never in the URL / query string.
    const key = getApiKey(false);
    if (key) ws.send(JSON.stringify({ type: "auth", api_key: key }));
  };
  ws.onclose = (evt) => {
    if (evt.code !== 4401 || STATE.ws !== ws) return;
    STATE.ws = null;
    clearApiKey();
    if (STATE.mode === "live_auto" && getApiKey(true)) {
      connectLiveWebSocket();
    } else {
      setMode("live_monitor");
      pill.textContent = "AUTO-TRADE REFUSED: API KEY REJECTED";
    }
  };
  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.account) updateAccountBanner(msg.account);
    if (msg.type === "tick" && msg.payload) {
      applySessionPayload(msg.payload, true);
      if (msg.order_event) {
        pill.textContent = `ORDER: ${msg.order_event.status || "SENT"} (${msg.order_event.symbol || STATE.ticker})`;
      }
    } else if (msg.error) {
      pill.textContent = msg.error;
    }
  };
  ws.onerror = () => {
    pill.textContent = "WS RECONNECTING...";
  };
}

async function submitManualOrder(side) {
  if (STATE.ticker.startsWith("DEMO")) {
    alert("Switch to a real US ticker (e.g. NVDA, SPY, AAPL) to submit Alpaca Paper orders.");
    return;
  }
  const bar = STATE.data?.bars?.[STATE.curBar];
  const qty = bar?.pos?.shares || 1;
  const pill = document.getElementById("pb-action-pill");
  pill.textContent = `SENDING PAPER ${side.toUpperCase()}...`;
  try {
    const res = await authFetch("/api/live/order", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ticker: STATE.ticker, side, qty }),
    });
    const json = await res.json();
    if (json.ok) {
      pill.textContent = `PAPER ${json.order.status}: ${json.order.symbol}`;
      refreshPaperAccount();
    } else {
      pill.textContent = `ORDER ERR: ${json.error || json.detail}`;
    }
  } catch (err) {
    pill.textContent = "ORDER FAILED";
  }
}

async function loadTickersList() {
  const container = document.getElementById("ticker-pills");
  try {
    const res = await fetch("/api/tickers");
    const json = await res.json();
    const items = [
      ...json.demos.map((d) => ({ ticker: d.ticker, label: d.label, date: d.date })),
      ...json.news.slice(0, 12).map((n) => ({ ticker: n.ticker, label: n.ticker, date: n.date })),
    ];
    container.innerHTML = items
      .map(
        (it) =>
          `<button class="tkr-pill ${it.ticker === STATE.ticker ? "active" : ""}" data-ticker="${it.ticker}" data-date="${it.date}">${it.label}</button>`
      )
      .join("");
    container.querySelectorAll(".tkr-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopPlayback();
        STATE.ticker = btn.dataset.ticker;
        STATE.sessionDate = btn.dataset.date;
        if (STATE.mode === "replay") {
          loadSession(btn.dataset.ticker, STATE.tf, btn.dataset.date);
        } else {
          connectLiveWebSocket();
        }
      });
    });
  } catch (err) {
    console.error("Failed loading tickers:", err);
  }
}

async function loadSession(ticker, tf, sessionDate = "auto") {
  STATE.ticker = ticker;
  STATE.tf = tf;
  STATE.sessionDate = sessionDate;

  // Update pill active states
  document.querySelectorAll(".tkr-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.ticker === ticker);
  });
  document.querySelectorAll(".tf-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tf === tf);
  });

  const pill = document.getElementById("pb-action-pill");
  pill.textContent = `LOADING ${ticker}...`;

  try {
    const url = `/api/session?ticker=${encodeURIComponent(ticker)}&strategy=${encodeURIComponent(STATE.strategy)}&tf=${encodeURIComponent(tf)}&session_date=${encodeURIComponent(sessionDate)}`;
    const res = await fetch(url);
    const json = await res.json();
    if (!res.ok || json.error) {
      pill.textContent = json.error || "LOAD ERROR";
      return;
    }
    applySessionPayload(json, false);
  } catch (err) {
    pill.textContent = "FETCH FAILED";
    console.error(err);
  }
}

function applySessionPayload(json, jumpToLatest) {
  STATE.data = json;
  if (json.bt_layout && json.bt_layout.nodes) {
    STATE.btNodes = json.bt_layout.nodes;
    STATE.btEdges = json.bt_layout.edges;
    if (!STATE.btNodes.some((n) => n.id === STATE.selectedNodeId)) {
      STATE.selectedNodeId = STATE.btNodes[1]?.id || STATE.btNodes[0]?.id;
    }
    buildBehaviorTreeDOM();
  }

  const maxIdx = Math.max(2, json.bars.length - 1);
  const scrubber = document.getElementById("bar-scrubber");
  scrubber.min = 2;
  scrubber.max = maxIdx;

  if (jumpToLatest) {
    STATE.curBar = maxIdx;
  } else if (STATE.pendingJumpBar != null && STATE.pendingJumpBar >= 2 && STATE.pendingJumpBar <= maxIdx) {
    STATE.curBar = STATE.pendingJumpBar;
    STATE.pendingJumpBar = null;
    STATE.pendingJumpTime = null;
  } else if (STATE.pendingJumpTime) {
    const targetHHMM = STATE.pendingJumpTime;
    STATE.pendingJumpTime = null;
    STATE.pendingJumpBar = null;
    const exactIdx = json.bars.findIndex((b) => b.time >= targetHHMM);
    STATE.curBar = exactIdx >= 2 ? exactIdx : maxIdx;
  } else {
    const firstEntry = json.events.find((e) => e.type.includes("ENTRY") || e.type.includes("LONG") || e.type.includes("SHORT"));
    STATE.curBar = STATE.ticker.startsWith("DEMO") && firstEntry ? firstEntry.bar : maxIdx;
  }
  scrubber.value = STATE.curBar;

  document.getElementById("active-display-name").textContent = json.meta.display_name || STATE.ticker;
  document.getElementById("headline-ticker").textContent = json.meta.headline || "";
  document.getElementById("footer-strategy-tag").textContent = json.meta.strategy_spec?.short || STATE.strategy.toUpperCase();
  document.getElementById("footer-catalyst").textContent = `CATALYST: ${json.meta.sentiment || "NEUTRAL"} • ${json.meta.session_date || ""}`;

  renderAll();
  if (document.getElementById("workspace")?.classList.contains("view-intel")) {
    loadTickerIntel(STATE.ticker);
  }
}

// ============================================================================
// CONTROLS & PLAYBACK
// ============================================================================

function bindControls() {
  // Execution mode pills (REPLAY | LIVE | AUTO PAPER)
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  // Manual Alpaca Paper Execution buttons
  document.getElementById("btn-manual-buy")?.addEventListener("click", () => submitManualOrder("buy"));
  document.getElementById("btn-manual-sell")?.addEventListener("click", () => submitManualOrder("sell"));
  document.getElementById("btn-manual-flatten")?.addEventListener("click", () => submitManualOrder("flatten"));

  // View tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      switchViewTab(btn.dataset.view);
    });
  });

  // Historic Review controls
  document.getElementById("hist-load-file-btn")?.addEventListener("click", () => {
    const sel = document.getElementById("hist-file-select");
    if (sel && sel.value) loadHistoricFile(sel.value);
  });
  document.getElementById("hist-run-btn")?.addEventListener("click", runOnDemandBacktest);
  document.querySelectorAll(".hf-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".hf-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      STATE.histFilter = btn.dataset.filter;
      renderHistoricTable();
    });
  });
  document.getElementById("hist-search-ticker")?.addEventListener("input", (e) => {
    STATE.histSearch = e.target.value.trim().toUpperCase();
    renderHistoricTable();
  });

  // Timeframe buttons
  document.querySelectorAll(".tf-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      stopPlayback();
      STATE.tf = btn.dataset.tf;
      if (STATE.mode === "replay") {
        loadSession(STATE.ticker, btn.dataset.tf, STATE.sessionDate);
      } else {
        connectLiveWebSocket();
      }
    });
  });

  // Custom ticker search
  const inp = document.getElementById("custom-ticker-input");
  const goCustom = () => {
    const val = inp.value.trim().toUpperCase();
    if (val) {
      stopPlayback();
      STATE.ticker = val;
      if (STATE.mode === "replay") {
        loadSession(val, STATE.tf, "auto");
      } else {
        connectLiveWebSocket();
      }
    }
  };
  document.getElementById("load-custom-btn").addEventListener("click", goCustom);
  inp.addEventListener("keydown", (e) => {
    if (e.key === "Enter") goCustom();
  });

  // Playback buttons
  document.getElementById("btn-start").addEventListener("click", () => {
    stopPlayback();
    setBar(Math.min(25, maxBar()));
  });
  document.getElementById("btn-prev").addEventListener("click", () => {
    stopPlayback();
    setBar(Math.max(2, STATE.curBar - 1));
  });
  document.getElementById("btn-next").addEventListener("click", () => {
    stopPlayback();
    setBar(Math.min(maxBar(), STATE.curBar + 1));
  });
  document.getElementById("btn-end").addEventListener("click", () => {
    stopPlayback();
    setBar(maxBar());
  });
  document.getElementById("btn-next-event").addEventListener("click", () => {
    stopPlayback();
    if (!STATE.data) return;
    const nxt = STATE.data.events.find((e) => e.bar > STATE.curBar);
    setBar(nxt ? nxt.bar : maxBar());
  });
  document.getElementById("btn-play").addEventListener("click", togglePlayback);

  document.getElementById("bar-scrubber").addEventListener("input", (e) => {
    stopPlayback();
    setBar(parseInt(e.target.value, 10));
  });

  document.getElementById("speed-select").addEventListener("change", () => {
    if (STATE.playing) {
      stopPlayback();
      togglePlayback();
    }
  });
}

function maxBar() {
  return STATE.data ? Math.max(2, STATE.data.bars.length - 1) : 2;
}

function setBar(idx) {
  STATE.curBar = idx;
  document.getElementById("bar-scrubber").value = idx;
  renderAll();
}

function togglePlayback() {
  const btn = document.getElementById("btn-play");
  if (STATE.playing) {
    stopPlayback();
    return;
  }
  if (STATE.curBar >= maxBar()) {
    STATE.curBar = Math.min(25, maxBar());
  }
  STATE.playing = true;
  btn.textContent = "⏸ PAUSE";
  btn.classList.add("playing");
  const ms = parseInt(document.getElementById("speed-select").value, 10) || 400;
  STATE.playTimer = setInterval(() => {
    if (STATE.curBar < maxBar()) {
      setBar(STATE.curBar + 1);
    } else {
      stopPlayback();
    }
  }, ms);
}

function stopPlayback() {
  STATE.playing = false;
  if (STATE.playTimer) {
    clearInterval(STATE.playTimer);
    STATE.playTimer = null;
  }
  const btn = document.getElementById("btn-play");
  btn.textContent = "▶ PLAY";
  btn.classList.remove("playing");
}

// ============================================================================
// RENDER MASTER
// ============================================================================

function renderAll() {
  if (!STATE.data || !STATE.data.bars.length) return;
  const bar = STATE.data.bars[STATE.curBar];
  const firstBar = STATE.data.bars[0];

  renderHeaderTelemetry(bar, firstBar);
  renderMainChart();
  renderBottomGauges(bar);
  renderBehaviorTree(bar);
  renderNodeInspector(bar);
}

function renderHeaderTelemetry(bar, firstBar) {
  const chg = firstBar.open ? ((bar.close - firstBar.open) / firstBar.open) * 100 : 0;
  document.getElementById("spot-price").textContent = `$${bar.close.toFixed(2)}`;
  const chgEl = document.getElementById("spot-change");
  chgEl.textContent = `${chg >= 0 ? "+" : ""}${chg.toFixed(2)}%`;
  chgEl.style.color = chg >= 0 ? "var(--green)" : "var(--red)";

  const regEl = document.getElementById("kpi-regime");
  regEl.textContent = `${bar.adx_14 >= 20 ? "TREND" : "RANGE"} (${bar.adx_14.toFixed(1)})`;

  const r2El = document.getElementById("kpi-r2");
  const dirTxt = bar.ch_slope < 0 ? "DOWN" : bar.ch_slope > 0 ? "UP" : "FLAT";
  r2El.textContent = `${bar.ch_r2.toFixed(2)} ${dirTxt}`;
  r2El.className = `kpi-val ${bar.ch_r2 >= 0.35 ? "green" : ""}`;

  const posEl = document.getElementById("kpi-pos");
  if (bar.pos) {
    posEl.textContent = `${bar.pos.side} ${bar.pos.shares}sh`;
    posEl.className = `kpi-val ${bar.pos.direction === 1 ? "green" : "red"}`;
  } else {
    posEl.textContent = "FLAT";
    posEl.className = "kpi-val yellow";
  }

  const pnlEl = document.getElementById("kpi-pnl");
  pnlEl.textContent = `${bar.total_pnl >= 0 ? "+" : "-"}$${Math.abs(bar.total_pnl).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  pnlEl.className = `kpi-val ${bar.total_pnl >= 0 ? "green" : "red"}`;

  document.getElementById("pb-time-label").textContent = `${bar.time} (Bar ${bar.bar} / ${maxBar()})`;
  document.getElementById("bt-tick-badge").textContent = `TICK ${bar.bar} • ${bar.time} (${STATE.tf.toUpperCase()})`;
  document.getElementById("footer-closed").textContent = `CLOSED TRADES: ${bar.closed_trades.length}`;
  document.getElementById("footer-clock").textContent = `${bar.time} ET • BAR ${bar.bar}/${maxBar()}`;

  const actPill = document.getElementById("pb-action-pill");
  if (bar.action) {
    actPill.textContent = `⚡ ${bar.action.replaceAll("_", " ")}`;
    actPill.style.borderColor = "var(--green)";
    actPill.style.color = "var(--green)";
  } else if (bar.pos) {
    actPill.textContent = bar.pos.tp1_taken ? `RUNNER TRAIL ($${bar.pos.stop_price.toFixed(2)})` : `HOLDING ${bar.pos.side}`;
    actPill.style.borderColor = "var(--yellow)";
    actPill.style.color = "var(--yellow)";
  } else {
    actPill.textContent = "SCANNING BAR...";
    actPill.style.borderColor = "var(--border-hi)";
    actPill.style.color = "var(--cyan)";
  }
}

// ============================================================================
// HIGH-DPI MULTI-PANE CANVAS CHART (GEXWIRE STYLE)
// ============================================================================

function renderMainChart() {
  const canvas = document.getElementById("main-chart-canvas");
  const rect = canvas.parentElement.getBoundingClientRect();
  if (rect.width < 20 || rect.height < 20) return;

  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(rect.width * dpr);
  canvas.height = Math.floor(rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const W = rect.width;
  const H = rect.height;
  const padL = 12;
  const padR = 64;
  const padT = 14;
  const padB = 22;
  const plotW = W - padL - padR;

  const priceH = Math.floor((H - padT - padB) * 0.65);
  const gap = 16;
  const stochTop = padT + priceH + gap;
  const stochH = H - stochTop - padB;

  ctx.fillStyle = "#0b1018";
  ctx.fillRect(0, 0, W, H);

  // Visible window: up to 65 bars ending at curBar
  const endIdx = STATE.curBar;
  const startIdx = Math.max(0, endIdx - 64);
  const slice = STATE.data.bars.slice(startIdx, endIdx + 1);
  if (!slice.length) return;

  const n = slice.length;
  const stepX = plotW / Math.max(n, 20);
  const xAt = (idxInSlice) => padL + (idxInSlice + 0.5) * stepX;

  // Price min/max
  let pMin = Infinity, pMax = -Infinity;
  for (const b of slice) {
    pMin = Math.min(pMin, b.low, b.ch_lower ?? b.low);
    pMax = Math.max(pMax, b.high, b.ch_upper ?? b.high);
  }
  const lastBar = slice[slice.length - 1];
  if (lastBar.pos) {
    pMin = Math.min(pMin, lastBar.pos.stop_price, lastBar.pos.entry_price);
    pMax = Math.max(pMax, lastBar.pos.stop_price, lastBar.pos.entry_price);
  }
  const pPad = (pMax - pMin) * 0.08 || 0.5;
  pMin -= pPad;
  pMax += pPad;
  const yPrice = (v) => padT + ((pMax - v) / (pMax - pMin)) * priceH;

  // Grid lines (price pane)
  ctx.strokeStyle = "rgba(30, 41, 59, 0.55)";
  ctx.lineWidth = 1;
  ctx.font = '10px "IBM Plex Mono", monospace';
  ctx.fillStyle = "#64748b";
  for (let g = 0; g <= 4; g++) {
    const y = padT + (priceH * g) / 4;
    const val = pMax - ((pMax - pMin) * g) / 4;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(2), W - padR + 6, y + 3);
  }

  // Shaded Organized Parallel Channel
  ctx.beginPath();
  let startedCh = false;
  for (let k = 0; k < n; k++) {
    if (slice[k].ch_upper != null) {
      const x = xAt(k), y = yPrice(slice[k].ch_upper);
      if (!startedCh) { ctx.moveTo(x, y); startedCh = true; } else ctx.lineTo(x, y);
    }
  }
  for (let k = n - 1; k >= 0; k--) {
    if (slice[k].ch_lower != null) {
      ctx.lineTo(xAt(k), yPrice(slice[k].ch_lower));
    }
  }
  if (startedCh) {
    ctx.closePath();
    ctx.fillStyle = "rgba(56, 189, 248, 0.09)";
    ctx.fill();
  }

  // Channel Upper & Lower dotted lines
  drawSeriesLine(ctx, slice, "ch_upper", xAt, yPrice, "rgba(56, 189, 248, 0.65)", 1.2, [4, 4]);
  drawSeriesLine(ctx, slice, "ch_lower", xAt, yPrice, "rgba(56, 189, 248, 0.65)", 1.2, [4, 4]);
  drawSeriesLine(ctx, slice, "ema_20", xAt, yPrice, "#22d3ee", 1.3);
  drawSeriesLine(ctx, slice, "ema_50", xAt, yPrice, "#f59e0b", 1.1);
  drawSeriesLine(ctx, slice, "vwap", xAt, yPrice, "rgba(226, 232, 240, 0.55)", 1.0, [3, 3]);

  // Candlesticks
  const candleW = Math.max(3, Math.min(11, stepX * 0.62));
  for (let k = 0; k < n; k++) {
    const b = slice[k];
    const x = xAt(k);
    const isUp = b.close >= b.open;
    const col = isUp ? "#00e676" : "#ff3b5c";
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.lineWidth = 1.2;

    // Wick
    ctx.beginPath();
    ctx.moveTo(x, yPrice(b.high));
    ctx.lineTo(x, yPrice(b.low));
    ctx.stroke();

    // Body
    const yO = yPrice(b.open), yC = yPrice(b.close);
    const top = Math.min(yO, yC);
    const bh = Math.max(1.5, Math.abs(yC - yO));
    ctx.fillRect(x - candleW / 2, top, candleW, bh);
  }

  // Active Position Entry & Stop Horizontal Lines
  if (lastBar.pos) {
    drawTagLine(ctx, yPrice(lastBar.pos.entry_price), padL, W - padR, "#22d3ee", `ENT ${lastBar.pos.entry_price.toFixed(2)}`, []);
    drawTagLine(ctx, yPrice(lastBar.pos.stop_price), padL, W - padR, "#ff3b5c", `${lastBar.pos.tp1_taken ? "TRL" : "STP"} ${lastBar.pos.stop_price.toFixed(2)}`, [5, 3]);
  }

  // Gexwire Glowing Yellow Spot Price Line
  drawTagLine(ctx, yPrice(lastBar.close), padL, W - padR, "#f5c518", `$${lastBar.close.toFixed(2)}`, []);

  // Event Markers on Price Chart
  for (const ev of STATE.data.events) {
    if (ev.bar < startIdx || ev.bar > endIdx) continue;
    const k = ev.bar - startIdx;
    const b = slice[k];
    const x = xAt(k);
    if (ev.type === "HOLY_GRAIL_LONG_ENTRY") {
      drawMarker(ctx, x, yPrice(b.low) + 12, "▲ LONG", "#00e676");
    } else if (ev.type === "HOLY_GRAIL_SHORT_ENTRY") {
      drawMarker(ctx, x, yPrice(b.high) - 10, "▼ SHORT", "#ff3b5c");
    } else if (ev.type.includes("TP1")) {
      drawMarker(ctx, x, yPrice(b.high) - 10, "★ TP1 50%", "#f5c518");
    } else if (ev.type.includes("STOP") || ev.type.includes("EXIT")) {
      drawMarker(ctx, x, yPrice(b.close) - 10, "✕ EXIT", "#fb7185");
    }
  }

  // ── PANE 2: DYNAMIC STRATEGY OSCILLATOR PANE ──────────────────────────────
  const spec = STATE.data.meta?.strategy_spec || {};
  const oscLines = spec.osc_lines || [
    { key: "d_60_10", color: "#e879f9", width: 2.0 },
    { key: "d_40_4", color: "#f59e0b", width: 1.3 },
    { key: "d_14_3", color: "#60a5fa", width: 1.3 },
    { key: "d_9_3", color: "#22d3ee", width: 2.0 },
  ];
  let oMin = 0, oMax = 100;
  if (Array.isArray(spec.osc_range) && spec.osc_range.length === 2) {
    [oMin, oMax] = spec.osc_range;
  } else {
    oMin = Infinity; oMax = -Infinity;
    for (const b of slice) {
      for (const ln of oscLines) {
        if (b[ln.key] != null) {
          oMin = Math.min(oMin, b[ln.key]);
          oMax = Math.max(oMax, b[ln.key]);
        }
      }
    }
    const padO = (oMax - oMin) * 0.15 || 0.2;
    oMin -= padO; oMax += padO;
  }
  const yStoch = (v) => stochTop + ((oMax - v) / Math.max(oMax - oMin, 1e-6)) * stochH;

  // Shaded zones
  for (const [z0, z1, zCol] of (spec.osc_zones || [])) {
    ctx.fillStyle = zCol;
    ctx.fillRect(padL, yStoch(z1), plotW, yStoch(z0) - yStoch(z1));
  }

  // Reference lines
  const refLevels = spec.osc_range ? [[80, "rgba(255,59,92,0.45)"], [50, "rgba(71,85,105,0.4)"], [20, "rgba(0,230,118,0.45)"]] : [[0, "rgba(148,163,184,0.5)"]];
  for (const [lvl, col] of refLevels) {
    if (lvl < oMin || lvl > oMax) continue;
    const y = yStoch(lvl);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = col;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#64748b";
    ctx.fillText(String(lvl), W - padR + 6, y + 3);
  }

  for (const ln of oscLines) {
    drawSeriesLine(ctx, slice, ln.key, xAt, yStoch, ln.color, ln.width || 1.6);
  }

  // X-axis time labels
  ctx.fillStyle = "#64748b";
  const labelEvery = Math.max(1, Math.floor(n / 7));
  for (let k = 0; k < n; k += labelEvery) {
    ctx.fillText(slice[k].time, xAt(k) - 14, H - 6);
  }
}

function drawSeriesLine(ctx, slice, key, xAt, yFn, color, width, dash = []) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  if (dash.length) ctx.setLineDash(dash);
  ctx.beginPath();
  let started = false;
  for (let k = 0; k < slice.length; k++) {
    const v = slice[k][key];
    if (v == null) continue;
    const x = xAt(k), y = yFn(v);
    if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();
}

function drawTagLine(ctx, y, x1, x2, color, label, dash) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.2;
  if (dash.length) ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(x1, y);
  ctx.lineTo(x2, y);
  ctx.stroke();
  ctx.fillStyle = color;
  ctx.fillRect(x2 + 2, y - 8, 58, 15);
  ctx.fillStyle = "#070a0f";
  ctx.font = 'bold 9.5px "IBM Plex Mono", monospace';
  ctx.fillText(label, x2 + 5, y + 3);
  ctx.restore();
}

function drawMarker(ctx, x, y, text, color) {
  ctx.save();
  ctx.font = 'bold 10px "IBM Plex Mono", monospace';
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.fillText(text, x, y);
  ctx.restore();
}

// ============================================================================
// BOTTOM 3-CARD GEXWIRE GAUGES
// ============================================================================

function renderBottomGauges(bar) {
  // 1. Quad Rotation Bands
  const bands = [
    { name: "9,3", val: bar.d_9_3, color: "#22d3ee" },
    { name: "14,3", val: bar.d_14_3, color: "#60a5fa" },
    { name: "40,4", val: bar.d_40_4, color: "#f59e0b" },
    { name: "60,10", val: bar.d_60_10, color: "#e879f9" },
  ];
  const allUnder20 = bands.every((b) => b.val < 20);
  const allOver80 = bands.every((b) => b.val > 80);
  const tag = document.getElementById("quad-status-tag");
  tag.textContent = allUnder20 ? "QUAD OVERSOLD <20" : allOver80 ? "QUAD OVERBOUGHT >80" : "ROTATING";
  tag.style.color = allUnder20 ? "var(--green)" : allOver80 ? "var(--red)" : "var(--text-dim)";

  document.getElementById("quad-bars").innerHTML = bands
    .map(
      (b) => `
      <div class="band-row">
        <span style="color:${b.color};font-weight:600">${b.name}</span>
        <div class="band-track"><div class="band-fill" style="width:${Math.min(100, Math.max(0, b.val))}%;background:${b.color}"></div></div>
        <span style="text-align:right;color:#e2e8f0">${b.val.toFixed(1)}</span>
      </div>`
    )
    .join("");

  // 2. Key Structural Levels (Gexwire Major Walls style)
  const lvls = [
    { lbl: "CH UPPER", val: bar.ch_upper, cls: "lvl-up" },
    { lbl: "SPOT PRICE", val: bar.close, cls: "lvl-spot" },
    { lbl: "20 EMA", val: bar.ema_20, cls: "" },
    { lbl: "VWAP", val: bar.vwap, cls: "" },
    { lbl: "CH LOWER", val: bar.ch_lower, cls: "" },
  ];
  if (bar.pos) {
    lvls.unshift({ lbl: "ENTRY PX", val: bar.pos.entry_price, cls: "lvl-entry" });
    lvls.push({ lbl: bar.pos.tp1_taken ? "TRAIL STOP" : "HARD STOP", val: bar.pos.stop_price, cls: "lvl-stop" });
  }
  const sortedLvls = lvls.filter((l) => l.val != null).sort((a, b) => b.val - a.val).slice(0, 5);
  document.getElementById("levels-list").innerHTML = sortedLvls
    .map((l) => `<div class="lvl-row ${l.cls}"><span>${l.lbl}</span><b>$${l.val.toFixed(2)}</b></div>`)
    .join("");

  // 3. Mini P&L Sparkline + Recent Events
  renderPnlSparkline();
  const visEvents = STATE.data.events.filter((e) => e.bar <= STATE.curBar).slice(-3).reverse();
  document.getElementById("mini-events").innerHTML = visEvents.length
    ? visEvents.map((e) => `<div class="ev-line"><span>${e.time} • <b>${e.type.replaceAll("_", " ")}</b></span><span>$${e.price.toFixed(2)}</span></div>`).join("")
    : `<div class="ev-line"><span>No signals fired yet up to ${bar.time}</span></div>`;
}

function renderPnlSparkline() {
  const canvas = document.getElementById("pnl-spark-canvas");
  const rect = canvas.parentElement.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(rect.width * dpr);
  canvas.height = Math.floor(rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);
  const slice = STATE.data.bars.slice(0, STATE.curBar + 1);
  const vals = slice.map((b) => b.total_pnl);
  const mn = Math.min(0, ...vals) - 20;
  const mx = Math.max(0, ...vals) + 20;
  const yOf = (v) => 6 + ((mx - v) / (mx - mn)) * (H - 12);

  // Zero line
  ctx.strokeStyle = "rgba(100,116,139,0.45)";
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(0, yOf(0));
  ctx.lineTo(W, yOf(0));
  ctx.stroke();
  ctx.setLineDash([]);

  const lastPnl = vals[vals.length - 1] || 0;
  const col = lastPnl >= 0 ? "#00e676" : "#ff3b5c";
  ctx.strokeStyle = col;
  ctx.lineWidth = 2;
  ctx.beginPath();
  vals.forEach((v, i) => {
    const x = (i / Math.max(1, vals.length - 1)) * W;
    const y = yOf(v);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

// ============================================================================
// UNREAL-STYLE ANIMATED BEHAVIOR TREE ENGINE
// ============================================================================

function buildBehaviorTreeDOM() {
  const nodesLayer = document.getElementById("bt-nodes-layer");
  const edgesLayer = document.getElementById("bt-edges-layer");
  nodesLayer.innerHTML = "";
  edgesLayer.innerHTML = "";

  // Create SVG edges (paths computed dynamically from actual DOM rects)
  for (const [fromId, toId] of STATE.btEdges) {
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("id", `edge-${fromId}-${toId}`);
    path.setAttribute("class", "bt-edge");
    path.setAttribute("marker-end", "url(#arrow-dim)");
    edgesLayer.appendChild(path);
  }

  // Create clickable HTML nodes positioned in % of container
  for (const n of STATE.btNodes) {
    const el = document.createElement("div");
    el.id = `bt-node-${n.id}`;
    el.className = `bt-node role-${n.role}`;
    el.style.left = `${n.x}%`;
    el.style.top = `${n.y}%`;
    el.innerHTML = `
      ${n.decorator ? `<div class="bt-decorator">◆ ${n.decorator}</div>` : ""}
      <div class="bt-node-head">
        <span class="bt-node-title">${n.title}</span>
        <span class="bt-node-num">${n.num}</span>
      </div>
      <div class="bt-node-sub" id="bt-sub-${n.id}">—</div>
    `;
    el.addEventListener("click", () => {
      STATE.selectedNodeId = n.id;
      if (STATE.data) {
        const cur = STATE.data.bars[STATE.curBar];
        renderBehaviorTree(cur);
        renderNodeInspector(cur);
      }
    });
    nodesLayer.appendChild(el);
  }
}

function layoutBehaviorTreeEdges() {
  const wrap = document.getElementById("bt-canvas-wrap");
  const svg = document.getElementById("bt-svg");
  if (!wrap || !svg) return;
  const wRect = wrap.getBoundingClientRect();
  if (wRect.width < 20 || wRect.height < 20) return;
  svg.setAttribute("viewBox", `0 0 ${wRect.width} ${wRect.height}`);

  for (const [fromId, toId] of STATE.btEdges) {
    const aEl = document.getElementById(`bt-node-${fromId}`);
    const bEl = document.getElementById(`bt-node-${toId}`);
    const path = document.getElementById(`edge-${fromId}-${toId}`);
    if (!aEl || !bEl || !path) continue;
    const a = aEl.getBoundingClientRect();
    const b = bEl.getBoundingClientRect();
    const x1 = a.left + a.width / 2 - wRect.left;
    const y1 = a.bottom - wRect.top;
    const x2 = b.left + b.width / 2 - wRect.left;
    const y2 = b.top - wRect.top - 4;
    const midY = (y1 + y2) / 2;
    path.setAttribute("d", `M ${x1} ${y1} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${y2}`);
  }
}

function renderBehaviorTree(bar) {
  const activeSet = new Set(bar.tree.active_edges || []);
  const nodesMap = bar.tree.nodes || {};

  for (const n of STATE.btNodes) {
    const el = document.getElementById(`bt-node-${n.id}`);
    const sub = document.getElementById(`bt-sub-${n.id}`);
    if (!el || !sub) continue;
    const info = nodesMap[n.id] || { status: "IDLE", subtitle: "—" };
    el.className = `bt-node role-${n.role} st-${info.status} ${STATE.selectedNodeId === n.id ? "selected" : ""}`;
    sub.textContent = info.subtitle || "—";
  }

  layoutBehaviorTreeEdges();

  for (const [fromId, toId] of STATE.btEdges) {
    const key = `${fromId}->${toId}`;
    const el = document.getElementById(`edge-${fromId}-${toId}`);
    if (!el) continue;
    const targetSt = nodesMap[toId]?.status || "IDLE";
    const fromSt = nodesMap[fromId]?.status || "IDLE";
    const isChainedActive =
      (targetSt === "ACTIVE" || targetSt === "TRIGGERED" || targetSt === "PASS" || targetSt === "DONE") &&
      (fromSt === "ACTIVE" || fromSt === "TRIGGERED" || fromSt === "PASS" || fromSt === "DONE");
    const isAct = activeSet.has(key) || isChainedActive;
    el.setAttribute("class", `bt-edge ${targetSt === "TRIGGERED" && isAct ? "triggered" : isAct ? "active" : ""}`);
    el.setAttribute("marker-end", isAct ? "url(#arrow-active)" : "url(#arrow-dim)");
  }
}

function renderNodeInspector(bar) {
  const nodeMeta = STATE.btNodes.find((n) => n.id === STATE.selectedNodeId) || STATE.btNodes[0];
  if (!nodeMeta) return;
  const info = (bar.tree.nodes || {})[nodeMeta.id] || { status: "IDLE", why: "No telemetry.", metrics: {} };

  const badge = document.getElementById("insp-status");
  badge.textContent = info.status;
  badge.className = `insp-badge st-${info.status}`;
  document.getElementById("insp-title").textContent = `#${nodeMeta.num} ${nodeMeta.title}`;
  document.getElementById("insp-role").textContent = `${nodeMeta.role.toUpperCase()} NODE • BAR ${bar.bar} (${bar.time})`;
  document.getElementById("insp-why").textContent = info.why;

  const kvHtml = Object.entries(info.metrics || {})
    .map(([k, v]) => `<div class="insp-kv"><span>${k}:</span><b>${v}</b></div>`)
    .join("");
  document.getElementById("insp-metrics").innerHTML = kvHtml || `<div class="insp-kv"><span>Status:</span><b>${info.status}</b></div>`;
}

// ============================================================================
// HISTORIC BACKTEST RUNNER & EXECUTED TRADES REVIEW
// ============================================================================

function switchViewTab(viewName) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === viewName));
  const ws = document.getElementById("workspace");
  ws.className = `workspace view-${viewName}`;
  if (viewName === "history") {
    loadHistoricFilesList();
    setTimeout(() => renderHistoricEquityCurve(), 40);
  } else if (viewName === "intel") {
    loadTickerIntel(STATE.ticker);
  } else {
    setTimeout(() => renderAll(), 40);
  }
}

async function loadTickerIntel(ticker) {
  const tkr = (ticker || STATE.ticker || "NVDA").toUpperCase();
  const nameEl = document.getElementById("intel-company-name");
  const sumEl = document.getElementById("intel-summary");
  const gridEl = document.getElementById("intel-fund-grid");
  const newsEl = document.getElementById("intel-news-list");
  if (!nameEl) return;

  nameEl.textContent = `Loading ${tkr} fundamentals & news...`;
  document.getElementById("intel-ticker-tag").textContent = tkr;
  try {
    const res = await fetch(`/api/ticker/intel?ticker=${encodeURIComponent(tkr)}`);
    const json = await res.json();
    const prof = json.profile || {};
    const fund = json.fundamentals || {};
    const news = json.news || [];

    nameEl.textContent = `${prof.name || tkr} (${tkr})`;
    document.getElementById("intel-source-badge").textContent = `SOURCE: ${json.source || "LIVE"}`;
    document.getElementById("intel-sector-pill").textContent = `${prof.sector || "—"} • ${prof.exchange || "US"}`;
    sumEl.textContent = prof.summary || "No business summary available for this symbol.";

    gridEl.innerHTML = Object.entries(fund)
      .map(([k, v]) => {
        const isLong = String(v).length > 42;
        return isLong
          ? `<div class="if-card if-wide"><span>${k}</span><p>${v}</p></div>`
          : `<div class="if-card"><span>${k}</span><b>${v}</b></div>`;
      })
      .join("") || `<div class="if-card if-wide"><span>Status</span><p>No fundamentals returned.</p></div>`;

    document.getElementById("intel-news-count").textContent = `${news.length} articles`;
    newsEl.innerHTML = news.length
      ? news
          .map((n) => {
            const s = (n.sentiment || "NEWS").toUpperCase();
            const sCls = s.includes("POS") || s === "BUY" ? "sent-pos" : (s.includes("NEG") || s === "SELL" ? "sent-neg" : "");
            const titleHtml = n.url
              ? `<a class="news-title" href="${n.url}" target="_blank" rel="noopener noreferrer">${n.title}</a>`
              : `<div class="news-title">${n.title}</div>`;
            return `
              <div class="news-card ${sCls}">
                <div class="news-meta">
                  <span>${n.source || "News"} • ${n.date || ""}</span>
                  <span class="news-badge ${sCls}">${s}</span>
                </div>
                ${titleHtml}
                ${n.summary ? `<div class="news-sum">${n.summary}</div>` : ""}
              </div>`;
          })
          .join("")
      : `<div class="news-card"><div class="news-title">No recent news articles found for ${tkr}.</div></div>`;
  } catch (err) {
    nameEl.textContent = `Failed loading intel for ${tkr}`;
  }
}

async function loadHistoricFilesList() {
  const sel = document.getElementById("hist-file-select");
  if (!sel) return;
  try {
    const res = await fetch("/api/history/files");
    const json = await res.json();
    const files = json.files || [];
    if (!files.length) {
      sel.innerHTML = `<option value="">No saved trade logs yet</option>`;
      return;
    }
    const prevVal = sel.value;
    sel.innerHTML = files
      .map((f) => `<option value="${f.file}">${f.file} (${f.trades} trades)</option>`)
      .join("");
    if (prevVal && files.some((f) => f.file === prevVal)) {
      sel.value = prevVal;
    } else if (!STATE.histTrades.length) {
      // Auto-load the newest saved trade log on first visit so trades appear immediately!
      await loadHistoricFile(files[0].file);
    }
  } catch (err) {
    console.error("Failed loading history files:", err);
  }
}

async function loadHistoricFile(fname) {
  const statusEl = document.getElementById("hist-run-status");
  statusEl.textContent = `Loading ${fname}...`;
  try {
    const res = await fetch(`/api/history/trades?file=${encodeURIComponent(fname)}`);
    const json = await res.json();
    if (!res.ok || json.error) {
      statusEl.textContent = json.error || "Load failed";
      return;
    }
    STATE.histTrades = json.trades || [];
    STATE.histMetrics = json.metrics || null;
    document.getElementById("hist-source-tag").textContent = fname;
    statusEl.textContent = `Loaded ${STATE.histTrades.length} trades from ${fname}`;
    renderHistoricMetrics();
    renderHistoricEquityCurve();
    renderHistoricTable();
  } catch (err) {
    statusEl.textContent = "Error loading CSV";
  }
}

async function runOnDemandBacktest() {
  const btn = document.getElementById("hist-run-btn");
  const statusEl = document.getElementById("hist-run-status");
  const days = parseInt(document.getElementById("hist-days-select").value, 10) || 5;
  const tickers = document.getElementById("hist-tickers-input").value.trim();

  btn.disabled = true;
  btn.textContent = "⏳ RUNNING...";
  statusEl.textContent = `Running ${STATE.strategy} (${STATE.tf}, ${days}d)...`;
  try {
    const res = await fetch("/api/backtest/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ strategy: STATE.strategy, tf: STATE.tf, days, tickers, base_risk: 250.0 }),
    });
    const json = await res.json();
    if (!res.ok || json.error) {
      statusEl.textContent = json.error || "Backtest error";
      return;
    }
    STATE.histTrades = json.trades || [];
    STATE.histMetrics = json.metrics || null;
    document.getElementById("hist-source-tag").textContent = `${json.strategy} • ${json.timeframe} • ${json.window}`;
    statusEl.textContent = `Done: ${STATE.histTrades.length} trades across ${json.tickers_tested} tickers (${json.window})`;
    renderHistoricMetrics();
    renderHistoricEquityCurve();
    renderHistoricTable();
    loadHistoricFilesList();
  } catch (err) {
    statusEl.textContent = "Backtest request failed";
  } finally {
    btn.disabled = false;
    btn.textContent = "▶ RUN BACKTEST";
  }
}

function renderHistoricMetrics() {
  const m = STATE.histMetrics;
  if (!m) return;
  document.getElementById("hk-trades").textContent = `${m.total_trades} (${m.wins}W/${m.losses}L)`;
  const wrEl = document.getElementById("hk-wr");
  wrEl.textContent = `${(m.win_rate * 100).toFixed(1)}%`;
  wrEl.style.color = m.win_rate >= 0.5 ? "var(--green)" : "var(--yellow)";

  const pfEl = document.getElementById("hk-pf");
  pfEl.textContent = m.profit_factor.toFixed(2);
  pfEl.style.color = m.profit_factor >= 1.0 ? "var(--green)" : "var(--red)";

  const rEl = document.getElementById("hk-avgr");
  rEl.textContent = `${m.avg_r >= 0 ? "+" : ""}${m.avg_r.toFixed(3)}R`;
  rEl.style.color = m.avg_r >= 0 ? "var(--green)" : "var(--red)";

  const pnlEl = document.getElementById("hk-pnl");
  pnlEl.textContent = `${m.net_pnl >= 0 ? "+" : "-"}$${Math.abs(m.net_pnl).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  pnlEl.style.color = m.net_pnl >= 0 ? "var(--green)" : "var(--red)";

  const ddEl = document.getElementById("hk-dd");
  ddEl.textContent = `${(m.max_dd_pct * 100).toFixed(2)}%`;
  ddEl.style.color = "var(--red)";
}

function renderHistoricEquityCurve() {
  const canvas = document.getElementById("hist-equity-canvas");
  if (!canvas || !STATE.histMetrics) return;
  const rect = canvas.parentElement.getBoundingClientRect();
  if (rect.width < 20 || rect.height < 20) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(rect.width * dpr);
  canvas.height = Math.floor(rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);
  const curve = STATE.histMetrics.equity_curve || [];
  if (!curve.length) return;

  const vals = [0, ...curve.map((p) => p.cum_pnl)];
  const mn = Math.min(...vals) - 50;
  const mx = Math.max(...vals) + 50;
  const yOf = (v) => 10 + ((mx - v) / Math.max(mx - mn, 1)) * (H - 20);

  // Zero line
  ctx.strokeStyle = "rgba(100,116,139,0.5)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(0, yOf(0));
  ctx.lineTo(W, yOf(0));
  ctx.stroke();
  ctx.setLineDash([]);

  const finalVal = vals[vals.length - 1];
  const col = finalVal >= 0 ? "#00e676" : "#ff3b5c";
  ctx.strokeStyle = col;
  ctx.lineWidth = 2;
  ctx.beginPath();
  vals.forEach((v, i) => {
    const x = (i / Math.max(1, vals.length - 1)) * (W - 10) + 5;
    const y = yOf(v);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function renderHistoricTable() {
  const tbody = document.getElementById("hist-trades-tbody");
  if (!tbody) return;
  const f = STATE.histFilter;
  const q = STATE.histSearch;

  const filtered = STATE.histTrades.filter((t) => {
    if (f === "WINS" && !(t.pnl > 0)) return false;
    if (f === "LOSSES" && !(t.pnl <= 0)) return false;
    if (f === "LONG" && t.side !== "LONG") return false;
    if (f === "SHORT" && t.side !== "SHORT") return false;
    if (q && !t.ticker.toUpperCase().includes(q) && !t.strategy.toUpperCase().includes(q) && !t.date.includes(q)) return false;
    return true;
  });

  document.getElementById("hist-count-tag").textContent = `${filtered.length} of ${STATE.histTrades.length} trades shown`;

  tbody.innerHTML = filtered
    .slice(0, 400)
    .map((t, idx) => {
      const pnlCls = t.pnl > 0 ? "td-win" : "td-loss";
      const sideCls = t.side === "LONG" ? "td-side-long" : "td-side-short";
      const pnlStr = `${t.pnl >= 0 ? "+" : "-"}$${Math.abs(t.pnl).toFixed(2)}`;
      const rStr = `${t.r_multiple >= 0 ? "+" : ""}${Number(t.r_multiple || 0).toFixed(2)}R`;
      return `
        <tr data-idx="${idx}">
          <td>${t.date}</td>
          <td><b>${t.ticker}</b></td>
          <td>${(t.timeframe || "1m").toUpperCase()}</td>
          <td>${t.strategy}</td>
          <td class="${sideCls}">${t.side}</td>
          <td>${t.entry_time || "—"}</td>
          <td>${t.exit_time || "—"}</td>
          <td>$${Number(t.entry_price || 0).toFixed(2)}</td>
          <td>$${Number(t.exit_price || 0).toFixed(2)}</td>
          <td class="${pnlCls}">${rStr}</td>
          <td class="${pnlCls}">${pnlStr}</td>
          <td>${t.exit_reason || "—"}</td>
          <td><button class="btn-replay-row" data-tidx="${idx}">▶ REPLAY</button></td>
        </tr>`;
    })
    .join("");

  // Click any row or ▶ REPLAY button to jump straight into that exact trade's chart + Behavior Tree!
  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      const t = filtered[parseInt(tr.dataset.idx, 10)];
      if (t) replayHistoricTrade(t);
    });
  });
}

function replayHistoricTrade(t) {
  stopPlayback();
  if (STATE.mode !== "replay") {
    disconnectLiveWebSocket();
    STATE.mode = "replay";
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === "replay"));
  }
  // Map setup names like BULL_FLAG_2020 / SUPER_LONG / BEAR_FLAG back to kurisko_quad
  const stratSel = document.getElementById("strategy-select");
  const knownIds = Array.from(stratSel?.options || []).map((o) => o.value);
  const mappedStrat = knownIds.includes(t.strategy) ? t.strategy : "kurisko_quad";
  STATE.strategy = mappedStrat;
  if (stratSel) stratSel.value = mappedStrat;

  STATE.pendingJumpBar = t.entry_bar != null ? Number(t.entry_bar) : null;
  STATE.pendingJumpTime = t.entry_time || null;
  switchViewTab("split");
  loadSession(t.ticker, t.timeframe || "1m", t.date || "auto");
}

init();
