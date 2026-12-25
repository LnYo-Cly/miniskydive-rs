//! Self-contained built-in `/console` web UI served directly by the loopback server.

/// Single-file HTML console for live event streaming, instruction dispatch, and hot config switching.
pub const CONSOLE_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MiniSkydive-rs Console</title>
<style>
  :root {
    --bg: #0b0e14; --panel: rgba(20, 25, 36, 0.86); --border: rgba(255,255,255,0.10);
    --text: #e6edf7; --muted: #8b98ad; --accent: #38bdf8; --ok: #34d399; --danger: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at top right, #172554 0%, var(--bg) 52%);
    color: var(--text); min-height: 100vh; display: flex; flex-direction: column;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 22px; border-bottom: 1px solid var(--border); backdrop-filter: blur(14px);
    background: rgba(11, 14, 20, 0.72); position: sticky; top: 0; z-index: 10;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; letter-spacing: 0.2px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--ok); box-shadow: 0 0 10px var(--ok); }
  .dot.off { background: var(--danger); box-shadow: none; }
  main {
    display: grid; grid-template-columns: 340px 1fr; gap: 16px; padding: 18px 22px; flex: 1;
    max-width: 1440px; width: 100%; margin: 0 auto;
  }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 16px; backdrop-filter: blur(16px); display: flex; flex-direction: column; gap: 12px;
  }
  h2 { margin: 0; font-size: 14px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
  label { display: flex; flex-direction: column; gap: 5px; font-size: 12px; color: var(--muted); }
  input, select, textarea {
    background: rgba(8, 11, 18, 0.85); color: var(--text); border: 1px solid var(--border);
    border-radius: 9px; padding: 9px 11px; font-size: 13px; outline: none;
  }
  input:focus, select:focus, textarea:focus { border-color: var(--accent); }
  .row { display: flex; gap: 8px; align-items: center; }
  .chk { flex-direction: row; align-items: center; gap: 8px; cursor: pointer; }
  button {
    border: 0; border-radius: 9px; padding: 9px 14px; font-size: 13px; font-weight: 600;
    cursor: pointer; background: var(--accent); color: #06131f; transition: opacity .15s;
  }
  button:hover { opacity: 0.9; }
  button.secondary { background: rgba(255,255,255,0.09); color: var(--text); }
  button.danger { background: var(--danger); color: #1c0505; }
  #feed {
    flex: 1; min-height: 360px; max-height: 62vh; overflow-y: auto;
    background: rgba(6, 9, 15, 0.78); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px;
    display: flex; flex-direction: column; gap: 6px;
  }
  .ev { padding: 6px 8px; border-radius: 7px; background: rgba(255,255,255,0.035); white-space: pre-wrap; word-break: break-word; }
  .ev.say { border-left: 3px solid var(--ok); }
  .ev.action { border-left: 3px solid var(--accent); }
  .ev.err { border-left: 3px solid var(--danger); color: #fecaca; }
  .pill { font-size: 12px; color: var(--muted); }
</style>
</head>
<body>
<header>
  <div class="brand"><span id="wsDot" class="dot off"></span> MiniSkydive-rs Console</div>
  <div class="row">
    <span id="ctxBadge" class="pill">Turns: 0 · Tokens: 0</span>
    <button class="secondary" onclick="clearContext()">Clear Memory</button>
    <button class="danger" onclick="stopTask()">Stop (Esc)</button>
  </div>
</header>
<main>
  <section class="card">
    <h2>Model &amp; Protocol</h2>
    <label>Dialect
      <select id="dialect">
        <option value="deepseek">HTTP SSE VLM (deepseek / OpenAI)</option>
        <option value="qwen_omni_realtime">Qwen-Omni-Realtime (Bailian WS)</option>
        <option value="openai_realtime">OpenAI Realtime WS</option>
        <option value="gemini_live">Google Gemini Live WS</option>
      </select>
    </label>
    <label>Base URL / WS Endpoint<input id="baseUrl" placeholder="https://api.openai.com/v1" /></label>
    <label>Model<input id="model" placeholder="deepseek-v4.1-flash" /></label>
    <label>API Token (leave blank to keep existing)<input id="token" type="password" placeholder="sk-..." /></label>
    <label class="chk"><input id="dryRun" type="checkbox" /> Dry-run (simulate OS input)</label>
    <label class="chk"><input id="maskInputs" type="checkbox" checked /> Mask sensitive input boxes</label>
    <div class="row">
      <button onclick="saveConfig()">Save &amp; Apply</button>
      <span id="cfgStatus" class="pill"></span>
    </div>
  </section>
  <section class="card">
    <h2>Live Full-Duplex Event Stream</h2>
    <div id="feed"></div>
    <div class="row">
      <input id="prompt" style="flex:1" placeholder="Type an instruction and press Enter (e.g. Open settings and check updates)..." onkeydown="if(event.key==='Enter') sendPrompt()" />
      <button onclick="sendPrompt()">Run</button>
    </div>
  </section>
</main>
<script>
const feed = document.getElementById('feed');
const wsDot = document.getElementById('wsDot');
const ctxBadge = document.getElementById('ctxBadge');

function appendEv(cls, label, body) {
  const div = document.createElement('div');
  div.className = 'ev ' + cls;
  div.textContent = '[' + new Date().toLocaleTimeString() + '] ' + label + (body ? '  ' + body : '');
  feed.appendChild(div);
  feed.scrollTop = feed.scrollHeight;
}

async function loadConfig() {
  const r = await fetch('/v1/config');
  const d = await r.json();
  if (!d.ok) return;
  const c = d.config;
  document.getElementById('dialect').value = c.llm.dialect;
  document.getElementById('baseUrl').value = c.llm.base_url;
  document.getElementById('model').value = c.llm.model;
  document.getElementById('dryRun').checked = !!c.agent.dry_run;
  document.getElementById('maskInputs').checked = !!c.agent.mask_inputs;
}

async function refreshContext() {
  const r = await fetch('/v1/context');
  const d = await r.json();
  if (d.ok && d.context) {
    ctxBadge.textContent = `Turns: ${d.context.turns} · Tokens: ${d.context.estimated_tokens}/${d.context.max_tokens}`;
  }
}

async function saveConfig() {
  const body = {
    dialect: document.getElementById('dialect').value,
    url: document.getElementById('baseUrl').value.trim(),
    model: document.getElementById('model').value.trim(),
    dry_run: document.getElementById('dryRun').checked,
    mask_inputs: document.getElementById('maskInputs').checked,
  };
  const tok = document.getElementById('token').value.trim();
  if (tok) body.token = tok;
  const r = await fetch('/v1/config', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const d = await r.json();
  document.getElementById('cfgStatus').textContent = d.ok ? 'Applied live' : (d.error || 'Error');
  document.getElementById('token').value = '';
}

async function sendPrompt() {
  const el = document.getElementById('prompt');
  const text = el.value.trim();
  if (!text) return;
  el.value = '';
  appendEv('', 'USER', text);
  await fetch('/v1/input/text', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ text }) });
}

async function stopTask() {
  await fetch('/v1/control/stop', { method: 'POST' });
}

async function clearContext() {
  await fetch('/v1/context/clear', { method: 'POST' });
  refreshContext();
}

function connectWs() {
  const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
  const ws = new WebSocket(proto + location.host + '/v1/stream');
  ws.onopen = () => { wsDot.classList.remove('off'); appendEv('say', 'CONNECTED', '/v1/stream'); };
  ws.onclose = () => { wsDot.classList.add('off'); setTimeout(connectWs, 1500); };
  ws.onmessage = (e) => {
    try {
      const ev = JSON.parse(e.data);
      if (ev.type === 'say') appendEv('say', 'SAY', ev.text);
      else if (ev.type === 'action.emit') appendEv('action', 'ACTION', ev.raw_line);
      else if (ev.type === 'error') appendEv('err', 'ERROR', ev.message);
      else appendEv('', ev.type.toUpperCase(), JSON.stringify(ev));
      refreshContext();
    } catch { appendEv('', 'RAW', e.data); }
  };
}

loadConfig();
refreshContext();
connectWs();
</script>
</body>
</html>
"#;
