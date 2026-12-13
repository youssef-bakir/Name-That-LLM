let remoteUrl = localStorage.getItem("ntl_remote_url") || "";
let samplesCache = [];
let lastPrediction = null;
let showAllModels = false;
let experimentsLoaded = false;
let experimentsCache = [];
let expFilter = "all";
let sessionHistory = [];
const activeLayers = { em: true, curly: true, straight: true, semi: true, discourse: true, hyphen: true };

const inp = document.getElementById("passage-input");
const modal = document.getElementById("remote-modal");

const VIEW_META = {
  inspector: ["Authorship Attribution Console", "Real-time 18-class LLM fingerprinting · Typography forensics · Kaggle Competition System"],
  forensics: ["Stylometry & Typography Lab", "6-axis stylometric fingerprint radar · 12 micro-artifact signals"],
  compare: ["A/B Dual Passage Arena", "Side-by-side authorship attribution & provider probability delta"],
  experiments: ["Experiments & LB Progression", "10-week engineering log from 0.3504 baseline to 0.721 Public LB"],
  pipeline: ["Hybrid Pipeline & Taxonomy", "Two-stage stacking architecture & 18 target frontier models"],
};

const DISCOURSE_RGX = /\b(however|furthermore|moreover|therefore|thus|consequently|ultimately|essentially|notably|specifically|indeed|meanwhile|additionally|alternatively|particularly|overall)\b/gi;
const HYPHEN_RGX = /\b([A-Za-z]+-[A-Za-z]+)\b/g;

function escHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function switchView(view) {
  document.querySelectorAll(".view-section").forEach((el) => { el.hidden = true; });
  document.getElementById(`view-${view}`).hidden = false;
  document.querySelectorAll(".nav-button").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === view);
  });
  const [title, sub] = VIEW_META[view] || VIEW_META.inspector;
  document.getElementById("view-title").textContent = title;
  document.getElementById("view-subtitle").textContent = sub;
  if (view === "experiments" && !experimentsLoaded) loadExperiments();
}

function updateCounts() {
  const text = inp.value.trim();
  const words = text ? text.split(/\s+/).length : 0;
  document.getElementById("word-count").textContent = `${words} words · ${inp.value.length} chars`;
  const pct = Math.min(100, (words / 274) * 100);
  const fill = document.getElementById("range-fill");
  const status = document.getElementById("range-status");
  fill.style.width = `${pct}%`;
  if (words === 0) {
    fill.style.background = "var(--cyan)";
    status.textContent = "Awaiting text (ideal: 36–274w)";
    status.style.color = "var(--muted)";
  } else if (words < 20) {
    fill.style.background = "var(--rose)";
    status.textContent = `${words}w — need at least 20w`;
    status.style.color = "var(--rose)";
  } else if (words < 36) {
    fill.style.background = "var(--amber)";
    status.textContent = `${words}w — usable (ideal: 36–274w)`;
    status.style.color = "var(--amber)";
  } else if (words <= 274) {
    fill.style.background = "var(--green)";
    status.textContent = `${words}w — optimal training range`;
    status.style.color = "var(--green)";
  } else {
    fill.style.background = "var(--blue)";
    status.textContent = `${words}w — extended passage`;
    status.style.color = "var(--blue)";
  }
}

function updateEngineBadge() {
  document.getElementById("engine-label").textContent = remoteUrl
    ? "Remote GPU · 0.721 LB"
    : "Local CPU · 0.4231 OOF";
}

function toggleRemoteModal() {
  modal.hidden = !modal.hidden;
  if (!modal.hidden) document.getElementById("remote-url-input").focus();
}

function saveRemoteUrl() {
  remoteUrl = document.getElementById("remote-url-input").value.trim();
  if (remoteUrl) localStorage.setItem("ntl_remote_url", remoteUrl);
  else localStorage.removeItem("ntl_remote_url");
  updateEngineBadge();
  toggleRemoteModal();
}

function clearRemoteUrl() {
  remoteUrl = "";
  document.getElementById("remote-url-input").value = "";
  localStorage.removeItem("ntl_remote_url");
  updateEngineBadge();
  toggleRemoteModal();
}

function showError(message) {
  const box = document.getElementById("error-box");
  box.textContent = message;
  box.hidden = false;
}

function highlightPassage(rawText) {
  let html = escHtml(rawText);
  const emSpacedCount = (rawText.match(/ \u2014 /g) || []).length;
  const emTightCount = (rawText.match(/(?<! )\u2014(?! )/g) || []).length;
  const curlyCount = (rawText.match(/[\u2018\u2019\u201c\u201d]/g) || []).length;
  const straightCount = (rawText.match(/['"]/g) || []).length;
  const semiCount = (rawText.match(/;/g) || []).length;
  const discourseCount = (rawText.match(DISCOURSE_RGX) || []).length;
  const hyphenCount = (rawText.match(HYPHEN_RGX) || []).length;

  document.getElementById("cnt-em").textContent = emSpacedCount + emTightCount;
  document.getElementById("cnt-curly").textContent = curlyCount;
  document.getElementById("cnt-straight").textContent = straightCount;
  document.getElementById("cnt-semi").textContent = semiCount;
  document.getElementById("cnt-discourse").textContent = discourseCount;
  document.getElementById("cnt-hyphen").textContent = hyphenCount;

  if (activeLayers.discourse) {
    html = html.replace(DISCOURSE_RGX, '<span class="hl-discourse" title="Discourse transition marker">$1</span>');
  }
  if (activeLayers.hyphen) {
    html = html.replace(HYPHEN_RGX, '<span class="hl-hyphen" title="Hyphenated compound modifier">$1</span>');
  }
  if (activeLayers.em) {
    html = html.replace(/ \u2014 /g, ' <span class="hl-em" title="Spaced em-dash (Claude Opus / GLM-5.3 signal)"> \u2014 </span> ');
    html = html.replace(/(?<! )(\u2014)(?! )/g, '<span class="hl-em" title="Tight em-dash (Claude Fable/Sonnet signal)">\u2014</span>');
  }
  if (activeLayers.curly) {
    html = html.replace(/([\u2018\u2019\u201c\u201d])/g, '<span class="hl-curly" title="Curly typography (GPT-5.6 / Kimi / Qwen)">$1</span>');
  }
  if (activeLayers.straight) {
    html = html.replace(/(&quot;|&#39;|')/g, '<span class="hl-straight" title="Straight ASCII quote/apostrophe">$1</span>');
  }
  if (activeLayers.semi) {
    html = html.replace(/;/g, '<span class="hl-semi" title="Semicolon (GPT-5.5/5.6 Sol / Opus 5)">;</span>');
  }

  const totalSignals = emSpacedCount + emTightCount + curlyCount + straightCount + semiCount + discourseCount + hyphenCount;
  const note = document.getElementById("hl-empty-note");
  if (totalSignals === 0) {
    note.hidden = false;
    note.textContent = "0 typographic quirks detected — clean ASCII punctuation itself is a strong Gemini / Qwen / GPT-6 Astra fingerprint.";
  } else {
    note.hidden = true;
  }
  return html;
}

function toggleLayer(layer) {
  activeLayers[layer] = !activeLayers[layer];
  document.querySelectorAll(`.legend-chip[data-layer="${layer}"]`).forEach((el) => {
    el.classList.toggle("off", !activeLayers[layer]);
  });
  if (inp.value.trim()) {
    document.getElementById("annotated-text").innerHTML = highlightPassage(inp.value);
  }
}

function clearPassage() {
  inp.value = "";
  document.querySelectorAll(".sample-pill").forEach((p) => p.classList.remove("active"));
  updateCounts();
  document.getElementById("annotated-text").textContent = "Paste or select a sample passage to inspect inline forensic markers.";
  document.getElementById("hl-empty-note").hidden = true;
  inp.focus();
}

function showSvgTip(evt, html) {
  const tip = document.getElementById("svg-tooltip");
  tip.innerHTML = html;
  tip.hidden = false;
  tip.style.left = `${evt.clientX + 14}px`;
  tip.style.top = `${evt.clientY - 12}px`;
}

function hideSvgTip() {
  document.getElementById("svg-tooltip").hidden = true;
}

function renderDonut(labs) {
  const svg = document.getElementById("labs-donut");
  const r = 46;
  const cx = 60;
  const cy = 60;
  const circ = 2 * Math.PI * r;
  let offset = 0;
  let circles = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="rgba(148,163,184,0.12)" stroke-width="14"/>`;
  labs.forEach((lab) => {
    const seg = lab.prob * circ;
    circles += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${lab.color}" stroke-width="14" stroke-dasharray="${seg.toFixed(2)} ${(circ - seg).toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 ${cx} ${cy})" />`;
    offset += seg;
  });
  svg.innerHTML = circles;
  document.getElementById("donut-top-lab").textContent = labs[0] ? `${(labs[0].prob * 100).toFixed(0)}%` : "—";
}

function renderRadar(radar) {
  const svg = document.getElementById("radar-svg");
  const cx = 160;
  const cy = 150;
  const maxR = 100;
  const axes = [
    ["Lexical TTR", radar.lexical_diversity],
    ["Sent. Length", radar.sentence_complexity],
    ["Em-Dash", radar.em_dash_signal],
    ["Curly Quotes", radar.curly_quote_signal],
    ["Punct. Density", radar.punctuation_density],
    ["Discourse", radar.discourse_markers],
  ];
  const n = axes.length;
  let out = "";
  [0.25, 0.5, 0.75, 1.0].forEach((scale) => {
    const pts = axes.map((_, i) => {
      const a = (Math.PI * 2 * i) / n - Math.PI / 2;
      return `${(cx + Math.cos(a) * maxR * scale).toFixed(1)},${(cy + Math.sin(a) * maxR * scale).toFixed(1)}`;
    }).join(" ");
    out += `<polygon points="${pts}" fill="none" stroke="rgba(148,163,184,0.16)" stroke-width="1"/>`;
  });

  axes.forEach(([label], i) => {
    const a = (Math.PI * 2 * i) / n - Math.PI / 2;
    const x2 = cx + Math.cos(a) * maxR;
    const y2 = cy + Math.sin(a) * maxR;
    const lx = cx + Math.cos(a) * (maxR + 22);
    const ly = cy + Math.sin(a) * (maxR + 18);
    out += `<line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="rgba(148,163,184,0.16)" stroke-width="1"/>`;
    out += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" fill="#b9c4d6" font-size="10" font-weight="700" text-anchor="middle" dominant-baseline="middle">${label}</text>`;
  });

  const valPts = axes.map(([, val], i) => {
    const a = (Math.PI * 2 * i) / n - Math.PI / 2;
    const r = (Math.max(8, val) / 100) * maxR;
    return `${(cx + Math.cos(a) * r).toFixed(1)},${(cy + Math.sin(a) * r).toFixed(1)}`;
  }).join(" ");

  out += `<polygon points="${valPts}" fill="rgba(45,212,191,0.22)" stroke="#2dd4bf" stroke-width="2.2"/>`;
  axes.forEach(([label, val], i) => {
    const a = (Math.PI * 2 * i) / n - Math.PI / 2;
    const r = (Math.max(8, val) / 100) * maxR;
    const vx = (cx + Math.cos(a) * r).toFixed(1);
    const vy = (cy + Math.sin(a) * r).toFixed(1);
    out += `<circle cx="${vx}" cy="${vy}" r="5" fill="#2dd4bf" stroke="#06080d" stroke-width="2" style="cursor:pointer" onmousemove="showSvgTip(event, '<strong>${label}</strong><br/>Score: <span class=mono>${val.toFixed(1)} / 100</span>')" onmouseleave="hideSvgTip()"/>`;
  });
  svg.innerHTML = out;
}

function renderModelsList(models) {
  const list = showAllModels ? models : models.slice(0, 6);
  const maxP = Math.max(0.01, models[0]?.prob || 1);
  document.getElementById("models-bars").innerHTML = list.map((m, i) => `
    <div class="model-row">
      <div class="rank mono">${String(i + 1).padStart(2, "0")}</div>
      <div class="model-detail"><strong>${escHtml(m.model)}</strong><span>${escHtml(m.lab)}</span></div>
      <div class="mini-track"><div class="mini-fill" style="width:${((m.prob / maxP) * 100).toFixed(1)}%;background:${m.color}"></div></div>
      <div class="mono" style="text-align:right;font-size:11px;font-weight:700">${(m.prob * 100).toFixed(1)}%</div>
    </div>
  `).join("");
}

function toggleAllModels() {
  showAllModels = !showAllModels;
  document.getElementById("toggle-all-models-btn").textContent = showAllModels ? "Show top 6" : "Show all 18";
  if (lastPrediction) renderModelsList(lastPrediction.models);
}

function renderResult(d) {
  lastPrediction = d;
  document.getElementById("res-model").textContent = d.top_model;
  const labTag = document.getElementById("res-lab");
  labTag.textContent = d.top_family;
  labTag.style.borderColor = d.top_color;
  labTag.style.color = d.top_color;
  document.getElementById("prediction-card").style.setProperty("--lab-glow", `${d.top_color}28`);

  document.getElementById("res-prob").textContent = `${(d.top_prob * 100).toFixed(1)}%`;
  document.getElementById("res-margin").textContent = `Margin +${(d.margin * 100).toFixed(1)}%`;
  document.getElementById("res-entropy").textContent = `Entropy ${d.entropy.toFixed(2)}`;
  document.getElementById("res-latency").textContent = `${d.latency_ms} ms`;
  document.getElementById("res-engine").textContent = `Engine · ${d.engine}`;

  // Radial gauge
  const circ = 263.89;
  const arc = document.getElementById("gauge-arc");
  arc.style.strokeDashoffset = (circ * (1 - Math.min(1, d.top_prob))).toFixed(2);
  arc.style.stroke = d.top_color || "#2dd4bf";

  // Sibling battle alert
  const sib = document.getElementById("sibling-alert");
  if (d.is_sibling_battle) {
    sib.hidden = false;
    document.getElementById("sibling-alert-text").textContent =
      `Intra-family sibling battle: ${d.top_model} (${(d.top_prob * 100).toFixed(1)}%) vs ${d.second_model} (${(d.second_prob * 100).toFixed(1)}%)`;
  } else {
    sib.hidden = true;
  }

  // Labs bars & donut
  document.getElementById("labs-bars").innerHTML = d.labs.map((lab) => `
    <div class="bar-row">
      <div class="bar-name"><span class="sample-dot" style="background:${lab.color}"></span>${escHtml(lab.lab)}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${(lab.prob * 100).toFixed(1)}%;background:${lab.color}"></div></div>
      <div class="bar-value mono">${(lab.prob * 100).toFixed(1)}%</div>
    </div>
  `).join("");
  renderDonut(d.labs);
  renderModelsList(d.models);

  // Highlighter
  document.getElementById("annotated-text").innerHTML = highlightPassage(inp.value);

  // Forensics tab
  const f = d.forensics;
  document.getElementById("fx-active-model").textContent = `Predicted: ${d.top_model}`;
  document.getElementById("fx-words").textContent = f.words;
  document.getElementById("fx-sents").textContent = f.sentences;
  document.getElementById("fx-avgsent").textContent = f.avg_sent_words;
  document.getElementById("fx-ttr").textContent = f.ttr.toFixed(2);
  document.getElementById("fx-hapax").textContent = f.hapax_ratio.toFixed(2);
  document.getElementById("fx-em-sp").textContent = f.em_spaced;
  document.getElementById("fx-em-un").textContent = f.em_unspaced;
  document.getElementById("fx-curly").textContent = f.curly_apos;
  document.getElementById("fx-straight").textContent = f.straight_apos;
  document.getElementById("fx-semi").textContent = f.semicolons;
  document.getElementById("fx-hyphen").textContent = f.hyphen_compounds;
  document.getElementById("fx-discourse").textContent = f.discourse_count;
  document.getElementById("fx-clues").innerHTML = f.clues.map((c) => `<div class="clue">${escHtml(c)}</div>`).join("");
  renderRadar(f.radar);

  // Record in session history (avoid consecutive duplicates)
  const rawSnippet = inp.value.trim().slice(0, 72);
  if (!sessionHistory.length || sessionHistory[0].text !== inp.value) {
    sessionHistory.unshift({
      text: inp.value,
      snippet: rawSnippet,
      result: d,
    });
    if (sessionHistory.length > 8) sessionHistory.pop();
    renderHistory();
  }
}

function renderHistory() {
  document.getElementById("history-count").textContent = `${sessionHistory.length} run${sessionHistory.length === 1 ? "" : "s"}`;
  document.getElementById("history-list").innerHTML = sessionHistory.map((item, idx) => `
    <button type="button" class="history-item" onclick="replayHistory(${idx})">
      <div style="min-width:0">
        <div style="font-size:12px;font-weight:700;color:${item.result.top_color}">${escHtml(item.result.top_model)}</div>
        <div class="history-snippet">${escHtml(item.snippet)}…</div>
      </div>
      <div class="mono" style="font-size:12px;font-weight:700;color:var(--text)">${(item.result.top_prob * 100).toFixed(1)}%</div>
    </button>
  `).join("");
}

function replayHistory(idx) {
  const item = sessionHistory[idx];
  if (!item) return;
  inp.value = item.text;
  updateCounts();
  renderResult(item.result);
}

async function runPredict() {
  const btn = document.getElementById("analyze-btn");
  const errorBox = document.getElementById("error-box");
  errorBox.hidden = true;
  btn.disabled = true;
  btn.querySelector("span").textContent = "Analyzing…";
  document.body.classList.add("loading");
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: inp.value,
        mode: document.getElementById("mode-select").value,
        remote_url: remoteUrl || null,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Prediction failed");
    renderResult(data);
  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false;
    btn.querySelector("span").textContent = "Identify Model";
    document.body.classList.remove("loading");
  }
}

function loadCompareSamples() {
  if (samplesCache.length >= 3) {
    document.getElementById("compare-a").value = samplesCache[0].text;
    document.getElementById("compare-b").value = samplesCache[2].text;
    runCompare();
  }
}

async function runCompare() {
  const errEl = document.getElementById("compare-error");
  errEl.hidden = true;
  const btn = document.getElementById("compare-btn");
  btn.disabled = true;
  btn.textContent = "Comparing…";
  try {
    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text_a: document.getElementById("compare-a").value,
        text_b: document.getElementById("compare-b").value,
        mode: document.getElementById("mode-select").value,
        remote_url: remoteUrl || null,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Comparison failed");

    document.getElementById("compare-results").hidden = false;
    document.getElementById("cmp-a-model").textContent = data.a.top_model;
    document.getElementById("cmp-a-lab").textContent = `${data.a.top_family} · Margin +${(data.a.margin * 100).toFixed(1)}%`;
    document.getElementById("cmp-a-prob").textContent = `${(data.a.top_prob * 100).toFixed(1)}%`;
    document.getElementById("cmp-a-lat").textContent = `${data.a.latency_ms} ms`;

    document.getElementById("cmp-b-model").textContent = data.b.top_model;
    document.getElementById("cmp-b-lab").textContent = `${data.b.top_family} · Margin +${(data.b.margin * 100).toFixed(1)}%`;
    document.getElementById("cmp-b-prob").textContent = `${(data.b.top_prob * 100).toFixed(1)}%`;
    document.getElementById("cmp-b-lat").textContent = `${data.b.latency_ms} ms`;

    document.getElementById("compare-deltas").innerHTML = data.lab_deltas.map((d) => {
      const sign = d.delta >= 0 ? "+" : "";
      const col = d.delta >= 0 ? "var(--cyan)" : "var(--blue)";
      const magPct = Math.min(50, Math.abs(d.delta) * 70);
      const leftPos = d.delta >= 0 ? (50 - magPct) : 50;
      return `
        <div class="delta-row">
          <div style="font-weight:700;display:flex;align-items:center;gap:6px"><span class="sample-dot" style="background:${d.color}"></span>${escHtml(d.lab)}</div>
          <div class="mono" style="color:var(--text-2)">${(d.prob_a * 100).toFixed(1)}%</div>
          <div class="diverge-track">
            <div class="diverge-center"></div>
            <div class="diverge-bar" style="left:${leftPos.toFixed(1)}%;width:${magPct.toFixed(1)}%;background:${col}"></div>
          </div>
          <div class="mono" style="color:var(--text-2);text-align:right">${(d.prob_b * 100).toFixed(1)}%</div>
          <div class="mono" style="color:${col};text-align:right;font-weight:700">${sign}${(d.delta * 100).toFixed(1)}%</div>
        </div>
      `;
    }).join("");
  } catch (err) {
    errEl.textContent = err.message;
    errEl.hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = "Compare Passages";
  }
}

async function loadExperiments() {
  try {
    const res = await fetch("/api/experiments");
    const data = await res.json();
    experimentsLoaded = true;
    experimentsCache = data.experiments || [];
    document.getElementById("exp-count-pill").textContent = experimentsCache.length;
    renderExperimentsTable();
    renderProgressionChart();
  } catch (err) {
    console.error(err);
  }
}

function setExpFilter(f) {
  expFilter = f;
  document.querySelectorAll("#exp-filters .sample-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.filter === f);
  });
  renderExperimentsTable();
}

function renderExperimentsTable() {
  const q = (document.getElementById("exp-search")?.value || "").trim().toLowerCase();
  const filtered = experimentsCache.filter((e) => {
    if (expFilter === "cpu" && !`${e.description} ${e.notes}`.toLowerCase().includes("cpu") && !e.id.includes("week00") && !e.id.includes("stylometry") && !e.id.includes("week03") && !e.id.includes("222k")) return false;
    if (expFilter === "gpu" && !`${e.description} ${e.notes}`.toLowerCase().includes("t4") && !e.id.includes("week09") && !e.id.includes("hybrid")) return false;
    if (expFilter === "lb" && !`${e.notes}`.toLowerCase().includes("lb=")) return false;
    if (q && !`${e.id} ${e.description} ${e.notes}`.toLowerCase().includes(q)) return false;
    return true;
  });
  document.getElementById("exp-summary").textContent = `${filtered.length} of ${experimentsCache.length} runs`;
  document.getElementById("exp-table-body").innerHTML = filtered.map((e) => `
    <tr>
      <td class="mono" style="font-weight:700;color:var(--text)">${escHtml(e.id)}</td>
      <td class="mono nowrap" style="color:var(--muted)">${escHtml(e.date)}</td>
      <td>${escHtml(e.description)}</td>
      <td class="nowrap">${e.cv !== null ? `<span class="score-pill mono">${(e.cv * 100).toFixed(2)}%</span>` : '<span class="mono" style="color:var(--blue);font-weight:700">LB 72.1%</span>'}</td>
      <td style="color:var(--text-2);font-size:11px">${escHtml(e.notes)}</td>
    </tr>
  `).join("");
}

function renderProgressionChart() {
  const milestones = [
    { label: "W0 LR", score: 0.3504, kind: "CV", detail: "TF-IDF word+char + LogReg baseline" },
    { label: "W2 Stack", score: 0.3882, kind: "CV", detail: "126 Stylometrics + Stage-2 LightGBM" },
    { label: "W3 Hier", score: 0.4034, kind: "CV", detail: "Hierarchical family->sibling + GBDT" },
    { label: "W4 Qwen", score: 0.4212, kind: "CV", detail: "Qwen2.5-0.5B Perplexity / GLTR" },
    { label: "W5 Cross", score: 0.4120, kind: "LB", detail: "Dual-LLM Cross-PPL + CatBoost (Public LB)" },
    { label: "W7 DeB-L", score: 0.4416, kind: "CV", detail: "DeBERTa-v3-large + 3-GBDT (Best Row CV)" },
    { label: "W9-10 GPU", score: 0.7210, kind: "LB", detail: "2xT4 Multi-Backbone + PB115 + Sibling Gating" },
  ];
  const svg = document.getElementById("progression-svg");
  const w = 920;
  const h = 250;
  const padL = 72;
  const padR = 46;
  const padT = 32;
  const padB = 42;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const minY = 0.25;
  const maxY = 0.80;

  let out = "";
  [0.3, 0.4, 0.5, 0.6, 0.7].forEach((tick) => {
    const y = padT + plotH - ((tick - minY) / (maxY - minY)) * plotH;
    out += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${w - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="4 4"/>`;
    out += `<text x="${padL - 14}" y="${y.toFixed(1)}" fill="#7c8aa1" font-size="11" text-anchor="end" dominant-baseline="middle">${(tick * 100).toFixed(0)}%</text>`;
  });

  const pts = milestones.map((m, i) => {
    const x = padL + 16 + (i / (milestones.length - 1)) * (plotW - 32);
    const y = padT + plotH - ((m.score - minY) / (maxY - minY)) * plotH;
    return { ...m, x, y };
  });

  const pathD = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ");
  const areaD = `${pathD} L ${pts[pts.length - 1].x.toFixed(1)} ${padT + plotH} L ${pts[0].x.toFixed(1)} ${padT + plotH} Z`;
  out += `<defs><linearGradient id="progGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#2dd4bf" stop-opacity="0.32"/><stop offset="100%" stop-color="#2dd4bf" stop-opacity="0.01"/></linearGradient></defs>`;
  out += `<path d="${areaD}" fill="url(#progGrad)"/>`;
  out += `<path d="${pathD}" fill="none" stroke="#2dd4bf" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>`;

  pts.forEach((p) => {
    const col = p.kind === "LB" ? "#38bdf8" : "#2dd4bf";
    out += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="6" fill="#06080d" stroke="${col}" stroke-width="3" style="cursor:pointer" onmousemove="showSvgTip(event, '<strong>${p.label}</strong> (${p.kind})<br/>Score: <span class=mono>${(p.score * 100).toFixed(2)}%</span><br/><span style=color:#b9c4d6>${p.detail}</span>')" onmouseleave="hideSvgTip()"/>`;
    out += `<text x="${p.x.toFixed(1)}" y="${(p.y - 15).toFixed(1)}" fill="${col}" font-size="11" font-weight="700" text-anchor="middle">${(p.score * 100).toFixed(1)}%</text>`;
    out += `<text x="${p.x.toFixed(1)}" y="${h - 14}" fill="#b9c4d6" font-size="11" font-weight="600" text-anchor="middle">${p.label}</text>`;
  });
  svg.innerHTML = out;
}

function renderTaxonomy(taxonomy) {
  document.getElementById("taxonomy-grid").innerHTML = taxonomy.map((t) => `
    <div class="tax-card">
      <div class="tax-head">
        <span style="display:flex;align-items:center;gap:8px"><span class="sample-dot" style="background:${t.color}"></span>${escHtml(t.lab)}</span>
        <span class="mono" style="font-size:11px;color:${t.color}">${t.models.length} ${t.models.length === 1 ? "model" : "models"}</span>
      </div>
      <div class="tax-models">
        ${t.models.map((m) => `<span class="tax-model-chip mono">${escHtml(m)}</span>`).join("")}
      </div>
    </div>
  `).join("");
}

function exportReport() {
  if (!lastPrediction) return;
  const blob = new Blob([JSON.stringify(lastPrediction, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `attribution-${lastPrediction.top_model}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

async function init() {
  document.getElementById("remote-url-input").value = remoteUrl;
  inp.addEventListener("input", updateCounts);
  inp.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runPredict();
    }
  });
  updateEngineBadge();

  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    samplesCache = data.samples || [];
    document.getElementById("sidebar-pool-tag").textContent = data.has_pool_bundle ? "222k Pool" : "Stylometry";
    if (data.labs_taxonomy) renderTaxonomy(data.labs_taxonomy);

    const strip = document.getElementById("sample-strip");
    samplesCache.forEach((sample, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-pill" + (idx === 0 ? " active" : "");
      btn.innerHTML = `<span class="sample-dot" style="background:var(--cyan)"></span><span>${escHtml(sample.title)} · ${escHtml(sample.hint)}</span>`;
      btn.addEventListener("click", () => {
        document.querySelectorAll(".sample-pill").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        inp.value = sample.text;
        updateCounts();
        runPredict();
      });
      strip.appendChild(btn);
    });

    if (samplesCache.length) {
      inp.value = samplesCache[0].text;
      updateCounts();
      runPredict();
      if (samplesCache.length >= 3) {
        document.getElementById("compare-a").value = samplesCache[0].text;
        document.getElementById("compare-b").value = samplesCache[2].text;
      }
    }
  } catch (err) {
    showError("Unable to initialize the local inference service.");
  }
}

modal.addEventListener("click", (e) => { if (e.target === modal) toggleRemoteModal(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !modal.hidden) toggleRemoteModal(); });

init();
