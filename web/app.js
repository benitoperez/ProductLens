"use strict";
const PENDING = '<span class="pending">Pending</span>';
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const isNum = x => typeof x === "number" && isFinite(x);
const pct = (x, d = 0) => isNum(x) ? (100 * x).toFixed(d) + "%" : PENDING;
const fmt = (x, d = 2) => isNum(x) ? x.toLocaleString(undefined, {minimumFractionDigits: d, maximumFractionDigits: d}) : PENDING;
const $ = id => document.getElementById(id);

let D, P;
const state = {app: null, pipe: null};

fetch("data/results.json", {cache: "no-cache"}).then(r => r.json()).then(d => {
  D = d; P = d.pipelines;
  renderOverview(); renderFindings(); renderHybrid(); setupOpps(); renderBenchmark(); renderMethod(); setupNav();
  $("footer-text").textContent = `Read-only snapshot generated ${new Date(d.generated_at).toUTCString().slice(5, 22)} UTC; interactive app runs locally.`;
}).catch(e => {
  document.querySelector("main").insertAdjacentHTML("afterbegin", `<p class="note">Could not load results.json (${esc(e)}).</p>`);
});

function pipeName(k) { return P[k] ? P[k].short : k; }
function pipeChip(k, label) { return `<span class="chip"><i style="background:${P[k].color}"></i>${esc(label || P[k].name)}</span>`; }
function largest(rows) { if (!rows || !rows.length) return []; const m = Math.max(...rows.map(r => r.sample_size)); return rows.filter(r => r.sample_size === m); }

/* ---------- overview ---------- */
const LOGO = {A: "assets/huggingface.svg", B: "assets/qwen.svg", C: "assets/claude.svg"};
const APP_ICON = a => `assets/app-${a}.png`;
const PIPE_INFO = {
  A: {logo: "assets/huggingface.svg", detail: "RoBERTa for sentiment, Qwen3 embeddings and HDBSCAN clustering for topics. Runs on my laptop."},
  B: {logo: "assets/qwen.svg", detail: "Qwen3 4B, a small general-purpose LLM, through Ollama. Runs on my laptop."},
  C: {logo: "assets/claude.svg", detail: "Claude Sonnet 5.5 through the Anthropic API. Runs in the cloud."},
};
function renderOverview() {
  document.querySelectorAll('[data-k="n_reviews"]').forEach(e => e.textContent = D.dataset.n.toLocaleString());
  $("pipe-legend").innerHTML = ["A", "B", "C"].map(k => `<div class="glass pipe-card">
    <img src="${PIPE_INFO[k].logo}" alt="" width="40" height="40">
    <div><div class="pn"><i style="background:${P[k].color}"></i>${esc(pipeName(k))}</div><div class="pd">${esc(PIPE_INFO[k].detail)}</div></div></div>`).join("");
  const runs = (D.timing || []).reduce((s, r) => s + (r.trials || 0), 0);
  const kp = [
    ["Reviews analyzed", D.dataset.n.toLocaleString()],
    ["Apps analyzed", Object.keys(D.dataset.by_app).length],
    ["AI approaches compared", Object.keys(P).length],
    ["Timed test runs", runs || "Pending"],
  ];
  $("kpis").innerHTML = kp.map(([l, v]) => `<div class="glass kpi"><div class="l">${esc(l)}</div><div class="v">${v}</div></div>`).join("");
}

/* ---------- findings ---------- */
function dur(sec) {
  if (!isNum(sec)) return PENDING;
  if (sec < 90) return `${Math.round(sec)} seconds`;
  return `${Math.round(sec / 60)} minutes`;
}
function money(v) { return "$" + (v < 0.01 ? v.toFixed(4) : v.toFixed(2)); }
function renderFindings() {
  const ov = (D.human_eval && D.human_eval.overall) || {};
  const accK = Object.keys(ov).sort((a, b) => ov[b].accuracy - ov[a].accuracy);
  const big = largest(D.timing || []);
  const fast = [...big].sort((a, b) => b.median_throughput - a.median_throughput);
  const costs = D.costs || {};
  const per1k = k => 1000 * ((costs[k].api_usd_per_review || 0) + (costs[k].electricity_usd_per_review_assumed || 0));
  const cheap = Object.keys(costs).sort((a, b) => per1k(a) - per1k(b));
  const nm = k => esc(pipeName(k));

  const card = (q, k, bigv, p) => `<div class="glass verdict"><div class="q">${q}</div>` +
    (k ? `<div class="w"><i style="background:${P[k].color}"></i>${nm(k)}</div>` : `<div class="w">${PENDING}</div>`) +
    `<div class="big">${bigv}</div><p>${p}</p></div>`;

  const v1 = accK.length ? card("Most accurate", accK[0], pct(ov[accK[0]].accuracy),
      `Got ${ov[accK[0]].correct} of ${ov[accK[0]].n} test reviews right. ` +
      accK.slice(1).map(k => `${nm(k)}: ${pct(ov[k].accuracy)}`).join(". ") + ".")
    : card("Most accurate", null, PENDING, "Needs human labels.");
  const v2 = fast.length ? card("Fastest", fast[0].pipeline, `${fmt(fast[0].median_throughput, 1)}<small> reviews per second</small>`,
      `Finished all ${fast[0].sample_size} reviews in ${dur(fast[0].median_s)}. ` +
      fast.slice(1).map(r => `${nm(r.pipeline)}: ${dur(r.median_s)}`).join(". ") + ".")
    : card("Fastest", null, PENDING, "Needs timing runs.");
  const what = k => k === "C" ? "in API fees" : "in electricity";
  const v3 = cheap.length ? card("Cheapest <span class=\"qs\">(per 1,000 reviews)</span>", cheap[0], money(per1k(cheap[0])),
      `Costs only electricity. ` + cheap.slice(1).map(k => `${nm(k)}: ${money(per1k(k))} ${what(k)}`).join(". ") + ".")
    : card("Cheapest <span class=\"qs\">(per 1,000 reviews)</span>", null, PENDING, "Needs cost data.");
  $("verdicts").innerHTML = v1 + v2 + v3;

  // key takeaway (first person, numbers pulled from the results)
  const h4 = D.h4 || {}, ha = h4.accuracy || {};
  const byK = Object.fromEntries(big.map(r => [r.pipeline, r]));
  const x = (a, b) => byK[a] && byK[b] ? Math.round(byK[a].median_throughput / byK[b].median_throughput) : null;
  const bal = (D.hybrid || {}).balanced_example;
  let k = `<div class="tt">Key takeaway: model routing</div><p class="takeaway-p">`;
  if (ov.C && ov.A && ov.B && bal && isNum(bal.full_c_usd_per_1k) && byK.A && byK.B) {
    const share = Math.round(100 * bal.share_escalated), costPart = Math.round(100 * bal.usd_per_1k / bal.full_c_usd_per_1k);
    k += `<b>Model routing seems like the best approach.</b> Instead of picking one model, the specialized model labels every review,
      and only the ~${share}% it is least sure about go to Claude. That matched Claude's accuracy (${pct(bal.accuracy)} on the ${bal.n} hand-labeled reviews)
      at about ${costPart}% of Claude's cost. The small local LLM I expected to be a cheap middle ground was the weakest option:
      ${pct(ov.B.accuracy)} accurate versus ${pct(ov.A.accuracy)} for the specialized model, and about ${x("A", "B")}x slower.
      <span class="thesis">You don't need a frontier LLM for every request, only for the ones a cheaper model can't handle confidently.</span>`;
  } else k += PENDING;
  $("takeaway").innerHTML = k + `</p>`;

  let t = `<div class="tt">Major tradeoff</div>`;
  if (accK.length > 1 && fast.length > 1) {
    const hi = accK[0], lo = accK[accK.length - 1];
    const gap = 100 * (ov[hi].accuracy - ov[lo].accuracy);
    const f0 = fast[0];
    const vs = fast.slice(1).sort((a, b) => a.median_throughput - b.median_throughput)
      .map(r => `${Math.round(f0.median_throughput / r.median_throughput)}x faster than the ${nm(r.pipeline)}`);
    t += `<p>Accuracy differed by ${gap.toFixed(0)} points: the ${nm(hi)} scored ${pct(ov[hi].accuracy)} and the ${nm(lo)} scored ${pct(ov[lo].accuracy)}.
      Speed differed far more: the ${nm(f0.pipeline)} was about ${vs.join(" and ")}.
      So the more expensive model is worth using only where its extra accuracy changes a decision. One way to get both is below.</p>`;
  } else t += `<p>${PENDING}</p>`;
  $("tradeoff").innerHTML = t;
}

/* ---------- hybrid routing ---------- */
function renderHybrid() {
  const H = D.hybrid, el = $("hybrid");
  const cur = H && H.curves && H.curves.C;
  if (!cur || !cur.length) { el.style.display = "none"; return; }
  const bal = H.balanced_example, full = cur[cur.length - 1];
  const start = Math.max(0, cur.findIndex(r => r.threshold === bal.threshold));
  const share = r => Math.round(100 * r.share_escalated) + "%";
  const basis = Object.entries(D.basis || {}).map(([k, v]) => `${esc(pipeName(k))}: topics from the ${esc(v.analysis || "n/a")}; accuracy from the ${esc(v.accuracy || "n/a")}`);
  el.innerHTML = `<div class="tt">Potential hybrid approach</div>
    <p class="lead">An optimal approach could be to mix them: the fast specialized model handles every review and Claude checks only the ones it is unsure about, which keeps accuracy high for much less cost. Drag the slider to choose how many reviews Claude checks.</p>
    <div class="hy-grid"><div>
      <div class="hy-stats">
        <div><b id="hy-share"></b><span>checked by Claude</span></div>
        <div><b id="hy-acc"></b><span>accuracy</span></div>
        <div><b id="hy-cost"></b><span>per 1,000 reviews</span></div>
      </div>
      <div class="hy-track">
        <input type="range" id="hy-range" min="0" max="${cur.length - 1}" step="1" value="${start}" aria-label="Share of reviews checked by Claude">
        <button type="button" class="hy-mark" id="hy-mark" style="left:calc(8px + (100% - 16px) * ${start / (cur.length - 1)})" title="Jump back to the balance point"><i></i>Balance point</button>
      </div>
      <div class="hy-ticks"><span>Fast model only</span><span>Claude only</span></div>
      <p id="hy-msg" class="hy-msg"></p>
    </div><div id="hy-chart" class="hy-chart"></div></div>
    <details class="more"><summary>More info</summary>
      <p>In this test, letting Claude check the ${share(bal)} of reviews the fast model was least sure about got ${pct(bal.accuracy)} of the test reviews right, the same as using Claude for everything.
      It cost about ${money(bal.usd_per_1k)} per 1,000 reviews instead of ${money(full.usd_per_1k)}, and ran about ${(bal.reviews_per_s / full.reviews_per_s).toFixed(1)}x faster.</p>
      <p>Nothing new was run for this. It combines the answers both models already gave. The cut-off was picked using the same 30 test reviews, so it should be checked on new reviews before relying on it.
      Sending the unsure reviews to the local LLM instead did not improve accuracy.</p>
      ${basis.length ? `<p class="dim">Data used. ${basis.join(". ")}.</p>` : ""}
    </details>`;
  const show = i => {
    const r = cur[i];
    $("hy-share").textContent = share(r);
    $("hy-acc").textContent = pct(r.accuracy);
    $("hy-cost").textContent = money(r.usd_per_1k);
    const part = Math.round(100 * r.usd_per_1k / full.usd_per_1k);
    $("hy-msg").innerHTML = r.share_escalated === 0 ? "Only the fast model. Cheapest and fastest, but the least accurate."
      : r.share_escalated === 1 ? "Claude checks every review. The most accurate, and the most expensive."
      : (r.threshold === bal.threshold ? "<b>Balanced:</b> " : "") +
        `Claude checks the ${share(r)} of reviews the fast model is least sure about. ${pct(r.accuracy)} accurate for ${part}% of Claude's full cost.`;
    if (window.Plotly && $("hy-chart").data) Plotly.restyle("hy-chart", {x: [[100 * r.share_escalated]], y: [[100 * r.accuracy]]}, [1]);
  };
  plot("hy-chart", [
    {type: "scatter", mode: "lines+markers", x: cur.map(r => 100 * r.share_escalated), y: cur.map(r => 100 * r.accuracy),
      line: {color: P.C.color, width: 2, shape: "hv"}, marker: {size: 6, color: P.C.color},
      customdata: cur.map(r => money(r.usd_per_1k)), hovertemplate: "%{x:.0f}% checked by Claude: %{y:.0f}% accurate, %{customdata} per 1,000<extra></extra>"},
    {type: "scatter", mode: "markers", x: [100 * cur[start].share_escalated], y: [100 * cur[start].accuracy],
      marker: {size: 15, color: "rgba(255,255,255,.95)", line: {color: P.C.color, width: 3}}, hoverinfo: "skip"}],
    {showlegend: false, margin: {l: 48, r: 14, t: 8, b: 42},
     xaxis: Object.assign({}, LAYOUT.xaxis, {title: "% of reviews checked by Claude", range: [-3, 103]}),
     yaxis: Object.assign({}, LAYOUT.yaxis, {title: "Accuracy (%)", range: [75, 103]})});
  $("hy-range").oninput = e => show(+e.target.value);
  $("hy-mark").onclick = () => { $("hy-range").value = start; show(start); };
  show(start);
}

/* ---------- opportunities ---------- */
function setupOpps() {
  const opp = D.opportunities || {};
  const pipes = ["C", "B", "A"].filter(k => opp[k]);
  if (!pipes.length) { $("opp-list").innerHTML = `<p class="note">${PENDING}</p>`; return; }
  state.pipe = pipes[0];
  const apps = Object.keys(opp[state.pipe]).sort();
  state.app = apps[0];
  const appName = a => esc(D.apps[a] ? D.apps[a].name : a);
  $("app-cards").innerHTML = apps.map(a => `<div class="glass app-card"><img src="${APP_ICON(a)}" alt="" width="40" height="40">
    <div><div class="an">${appName(a)}</div><div class="ac">${esc(D.apps[a] ? D.apps[a].category : "")}</div></div></div>`).join("");
  $("app-switch").innerHTML = apps.map(a => `<button role="tab" data-app="${a}"><img class="ico" src="${APP_ICON(a)}" alt="">${appName(a)}</button>`).join("");
  $("pipe-switch").innerHTML = pipes.map(k => `<button role="tab" data-pipe="${k}"><img class="ico" src="${LOGO[k]}" alt="">${esc(pipeName(k))}</button>`).join("");
  $("app-switch").onclick = e => { const b = e.target.closest("button"); if (b) { state.app = b.dataset.app; renderOpps(); } };
  $("pipe-switch").onclick = e => { const b = e.target.closest("button"); if (b) { state.pipe = b.dataset.pipe; renderOpps(); } };
  renderOpps();
}

function renderOpps() {
  document.querySelectorAll("#app-switch button").forEach(b => b.setAttribute("aria-selected", b.dataset.app === state.app));
  document.querySelectorAll("#pipe-switch button").forEach(b => b.setAttribute("aria-selected", b.dataset.pipe === state.pipe));
  const o = (D.opportunities[state.pipe] || {})[state.app];
  if (!o) { $("opp-list").innerHTML = `<p class="note">No topics for this combination yet.</p>`; $("sens").innerHTML = ""; return; }
  const col = P[state.pipe].color;
  const appName = D.apps[state.app] ? D.apps[state.app].name : state.app;
  const placed = 1 - (o.unassigned_share || 0);
  $("coverage").innerHTML = `${esc(pipeName(state.pipe))} placed <b>${pct(placed)}</b> of ${esc(appName)} reviews into topics` +
    (o.unassigned_share > 0.1 ? `; the other ${pct(o.unassigned_share)} had no clear topic, so each topic's share of reviews is smaller.` : ".");
  const row = (r, i) => {
    const q = (r.quotes || []).map(x => `<blockquote>${esc(x.text)}<small>Google Play review - ${esc(x.date)}</small></blockquote>`).join("");
    const kw = (r.keywords || []).length ? `<div class="kw">${r.keywords.map(k => `<span>${esc(k)}</span>`).join("")}</div>` : "";
    const tags = (r.negativity < 0.2 ? `<span class="tag">Mostly positive</span>` : "") + (r.n_reviews < 5 ? `<span class="tag">Few reviews</span>` : "");
    return `<details class="glass opp${i === 0 ? " first" : ""}"${i === 0 ? " open" : ""}><summary>
      <span class="rk">${r.rank}</span>
      <span><span class="nm">${esc(r.theme_name)}</span>${tags}<br><span class="meta">${r.n_reviews} review${r.n_reviews === 1 ? "" : "s"} - ${pct(r.negativity)} negative</span></span>
      <span class="bar"><span style="width:${Math.max(2, r.score)}%;background:${col}"></span></span>
      <span class="sc">${fmt(r.score, 0)}</span></summary>
      <div class="body">
        <div class="comp"><div><div class="l">% of reviews</div><div class="v">${pct(r.share, 1)}</div></div>
          <div><div class="l">% negative reviews</div><div class="v">${pct(r.negativity)}</div></div>
          <div><div class="l">Recent (latest quarter)</div><div class="v">${isNum(r.recency) ? pct(r.recency) : "n/a"}</div></div></div>
        ${q || '<p class="note">No quotes available.</p>'}${kw}
      </div></details>`;
  };
  const first5 = o.top.slice(0, 5).map(row).join(""), rest = o.top.slice(5);
  $("opp-list").innerHTML = first5 + (rest.length ? `<details class="more rest"><summary>Show all the rest (${rest.length} more)</summary>
    <div class="opp-list">${rest.map((r, i) => row(r, i + 5)).join("")}</div></details>` : "");
  const s = o.sensitivity_summary || {};
  const leaders = (s.stable_leaders || []);
  const answer = leaders.length
    ? `<b>Mostly no.</b> Whichever of the 5 weightings we use, ${leaders.map(x => `<b>${esc(x)}</b>`).join(" and ")} stay${leaders.length === 1 ? "s" : ""} in the top 3.`
    : `<b>Somewhat.</b> No topic stayed in the top 3 under all 5 weightings, so treat close scores as ties.`;
  $("sens").innerHTML = `<h3>Does the ranking depend on the weights?</h3>
    <p class="ans">${answer}</p>
    <details class="more"><summary>How did we score?</summary>
      <p>Score (0 to 100) = 50% how many reviews mention the topic + 35% how negative they are + 15% how recent they are (latest quarter).</p>
      <p>To check the weights do not decide the answer, we re-ranked every topic under 5 weightings: baseline, demand-driven, dissatisfaction-driven, emerging-issue-driven and equal. On average a topic moved ${fmt(s.mean_rank_range, 1)} places (most: ${s.max_rank_range ?? "n/a"}).${o.unassigned_share > 0 ? ` ${pct(o.unassigned_share)} of reviews had no clear topic and are not ranked.` : ""}</p>
    </details>`;
}

/* ---------- benchmark ---------- */
const LAYOUT = {
  paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", margin: {l: 48, r: 12, t: 8, b: 44},
  font: {family: "Roboto, system-ui, sans-serif", color: "#525252", size: 12}, showlegend: false,
  xaxis: {gridcolor: "rgba(0,0,0,.07)", zeroline: false}, yaxis: {gridcolor: "rgba(0,0,0,.07)", zeroline: false},
};
const CFG = {displayModeBar: false, responsive: true};
function plot(id, data, layout) {
  const go = () => window.Plotly ? Plotly.newPlot(id, data, Object.assign({}, LAYOUT, layout), CFG) : setTimeout(go, 150);
  go();
}
function pendingBox(id, msg) { $(id).innerHTML = `<div style="display:grid;place-items:center;height:100%;color:var(--warn)">${msg || "Pending"}</div>`; }

function renderBenchmark() {
  const ov = (D.human_eval && D.human_eval.overall) || {};
  const ks = ["A", "B", "C"].filter(k => ov[k]);
  if (ks.length) {
    plot("ch-acc", [{type: "bar", x: ks.map(pipeName), y: ks.map(k => 100 * ov[k].accuracy),
      marker: {color: ks.map(k => P[k].color + "B3"), line: {color: ks.map(k => P[k].color), width: 1}},
      error_y: {type: "data", symmetric: false, array: ks.map(k => 100 * (ov[k].ci_high - ov[k].accuracy)),
        arrayminus: ks.map(k => 100 * (ov[k].accuracy - ov[k].ci_low)), color: "#404040", thickness: 1.2, width: 6},
      text: ks.map(k => (100 * ov[k].accuracy).toFixed(0) + "%"), textposition: "inside", insidetextanchor: "start", textfont: {color: "#FFFFFF", size: 14},
      hovertemplate: "%{x}: %{y:.0f}%<extra></extra>"}],
      {margin: {l: 52, r: 12, t: 8, b: 84},
       xaxis: Object.assign({}, LAYOUT.xaxis, {ticklabelstandoff: 10}),
       yaxis: Object.assign({}, LAYOUT.yaxis, {range: [0, 105], title: "Accuracy (%)"}),
       images: ks.map((k, i) => ({source: LOGO[k], xref: "x", yref: "paper", x: i, y: -0.17, sizex: 0.5, sizey: 0.1,
         xanchor: "center", yanchor: "top", sizing: "contain", layer: "above"}))});
  } else pendingBox("ch-acc");
  if (!ov.C) $("ch-acc").insertAdjacentHTML("afterend", `<p class="note">Claude (C): <span class="pending">pending</span>.</p>`);

  const big = largest(D.timing || []);
  if (big.length) {
    plot("ch-thr", [{type: "bar", orientation: "h", y: big.map(r => pipeName(r.pipeline)), x: big.map(r => r.median_throughput),
      marker: {color: big.map(r => P[r.pipeline].color + "B3"), line: {color: big.map(r => P[r.pipeline].color), width: 1}},
      text: big.map(r => r.median_throughput.toFixed(r.median_throughput < 10 ? 2 : 1) + "/s"), textposition: "outside", cliponaxis: false,
      hovertemplate: "%{y}: %{x:.2f} reviews/s<extra></extra>"}],
      {margin: {l: 140, r: 56, t: 8, b: 44}, xaxis: Object.assign({}, LAYOUT.xaxis, {type: "log", dtick: 1, title: `reviews/s at n=${big[0].sample_size}`}),
       yaxis: Object.assign({}, LAYOUT.yaxis, {ticklabelstandoff: 36}),
       images: big.map((r, i) => ({source: LOGO[r.pipeline], xref: "paper", yref: "y", x: -0.015, y: i, sizex: 0.07, sizey: 0.42,
         xanchor: "right", yanchor: "middle", sizing: "contain", layer: "above"}))});
  } else pendingBox("ch-thr");

  const tt = D.timing || [];
  if (tt.length && new Set(tt.map(r => r.sample_size)).size > 1) {
    const traces = ["A", "B", "C"].filter(k => tt.some(r => r.pipeline === k)).map(k => {
      const g = tt.filter(r => r.pipeline === k).sort((a, b) => a.sample_size - b.sample_size);
      return {type: "scatter", mode: "lines+markers", name: pipeName(k), x: g.map(r => r.sample_size), y: g.map(r => r.median_s),
        line: {color: P[k].color, width: 2.4}, marker: {size: 7},
        error_y: {type: "data", symmetric: false, array: g.map(r => r.max_s - r.median_s), arrayminus: g.map(r => r.median_s - r.min_s), color: P[k].color, thickness: 1, width: 4}};
    });
    const ends = ["A", "B", "C"].filter(k => tt.some(r => r.pipeline === k)).map(k => {
      const g = tt.filter(r => r.pipeline === k).sort((a, b) => b.sample_size - a.sample_size)[0];
      return {source: LOGO[k], xref: "paper", yref: "y", x: 1.015, y: Math.log10(g.median_s), sizex: 0.06, sizey: 0.45,
        xanchor: "left", yanchor: "middle", sizing: "contain", layer: "above"};
    });
    plot("ch-size", traces, {showlegend: true, legend: {orientation: "h", y: -0.25}, margin: {l: 52, r: 40, t: 8, b: 70}, images: ends,
      xaxis: Object.assign({}, LAYOUT.xaxis, {title: "reviews"}), yaxis: Object.assign({}, LAYOUT.yaxis, {type: "log", dtick: 1, title: "seconds (log)"})});
  } else pendingBox("ch-size");

  const costs = D.costs || {};
  const rows = ["A", "B", "C"].map(k => {
    const nameCell = `<span class="pl-name"><img src="${LOGO[k]}" alt="" width="18" height="18">${esc(pipeName(k))}</span>`;
    if (!costs[k]) return `<tr><td>${nameCell}</td><td>${PENDING}</td><td>${PENDING}</td><td></td></tr>`;
    const per = costs[k].api_usd_per_review + costs[k].electricity_usd_per_review_assumed;
    return `<tr><td>${nameCell}</td><td>$${fmt(1000 * per, per * 1000 < 0.01 ? 4 : 2)}</td><td>$${fmt(100000 * per, 2)}</td>
      <td class="meta nw" style="color:var(--muted);font-size:12px">${k === "C" ? "measured tokens" : "assumed " + costs[k].assumptions.watts + " W"}</td></tr>`;
  }).join("");
  $("cost-table").innerHTML = `<div class="tbl"><table><thead><tr><th>Pipeline</th><th>Per 1,000</th><th>Per 100,000 (projected)</th><th>Basis</th></tr></thead><tbody>${rows}</tbody></table></div>
    <p class="note">Local pipelines have no per-token bill, but hardware, power and upkeep are not free.</p>`;

  const sig = (D.human_eval && D.human_eval.significance) || [];
  const boot = Object.fromEntries(((D.human_eval && D.human_eval.bootstrap) || []).map(b => [b.pair, b]));
  const name = s => s.replace(/\b([ABC])\b/g, m => pipeName(m));
  const ovA = (D.human_eval && D.human_eval.overall) || {};
  $("sig-table").innerHTML = sig.length ? `<div class="tbl"><table class="sig"><thead><tr><th>Comparison</th><th>More accurate</th><th>Accuracy gap</th><th>Likely range of the gap</th><th>Reviews only one got right</th><th class="nw">p-value</th><th>Real difference?</th></tr></thead><tbody>` +
    sig.map(s => {
      const b = boot[s.pair] || {};
      const aWins = ovA[s.a].accuracy >= ovA[s.b].accuracy, w = aWins ? s.a : s.b, l = aWins ? s.b : s.a;
      const sign = aWins ? 1 : -1;
      const lo = isNum(b.lo) ? Math.min(sign * b.lo, sign * b.hi) : null, hi = isNum(b.hi) ? Math.max(sign * b.lo, sign * b.hi) : null;
      const pts = v => (v > 0 ? "+" : "") + (100 * v).toFixed(0);
      const onlyW = aWins ? s.a_only_correct : s.b_only_correct, onlyL = aWins ? s.b_only_correct : s.a_only_correct;
      return `<tr><td>${pipeName(s.a)} vs ${pipeName(s.b)}</td>
      <td><span class="chip"><img src="${LOGO[w]}" alt="" width="16" height="16">${esc(pipeName(w))}</span></td>
      <td class="nw"><b>+${(100 * (ovA[w].accuracy - ovA[l].accuracy)).toFixed(0)} pts</b><div class="dim">${pct(ovA[w].accuracy)} vs ${pct(ovA[l].accuracy)}</div></td>
      <td class="nw">${lo !== null ? pts(lo) + " to " + pts(hi) + " pts" : PENDING}</td>
      <td><b>${s.discordant}</b><div class="dim">${esc(pipeName(w))} ${onlyW}, ${esc(pipeName(l))} ${onlyL}</div></td>
      <td>${s.p_holm.toFixed(3)}</td>
      <td class="nw">${s.significant_holm ? '<span class="st sup">Yes</span>' : '<span class="st inc">Not proven yet</span>'}</td></tr>`; }).join("") + `</tbody></table></div>`
    : `<p>${PENDING}</p>`;

  const H = D.hypotheses || {};
  const label = {H1: "Frontier LLM is most accurate", H2: "Specialized ML is fastest", H3: "Specialized ML is cheapest at scale",
    H4: "LLMs handle tricky, mixed reviews better", H5: "Which topics are more useful to a product team"};
  const cls = s => s.startsWith("Supported") ? "sup" : s.startsWith("Not supported") ? "not" : s.startsWith("Pending") ? "pen" : "inc";
  $("hyp").innerHTML = Object.entries(H).map(([h, v]) => `<div class="hyp">
    <div class="t">${h} - ${esc(label[h] || "")} <span class="st ${cls(v.status)}">${esc(v.status)}</span></div>
    <p>${esc(name(v.basis))}</p></div>`).join("");
}

/* ---------- method ---------- */
function renderMethod() {
  const m = D.dataset;
  const items = [
    `Data: ${esc(m.source || "Google Play public reviews")}. ${esc(m.selection || "")}`,
    `Identical inputs, label definitions, output format and scoring code for all three pipelines.`,
    `Human reference: ${D.human ? D.human.n_labeled : 0} reviews labeled blind (no model output or star rating shown), stratified by app and rating.`,
    `Statistics: 95% Wilson confidence intervals, exact McNemar tests with Holm correction, paired bootstrap for accuracy gaps.`,
    `Timing: repeated warm trials with model loading measured separately; pipeline order rotated each trial.`,
    `Claude pricing: $${D.pricing.per_mtok ? D.pricing.per_mtok.input : "?"} / $${D.pricing.per_mtok ? D.pricing.per_mtok.output : "?"} per million input/output tokens (verified ${esc(D.pricing.date)}).`,
  ];
  items.push(`Hypotheses: called Supported when the result points the expected way, the gap is large enough to matter in practice (10+ points), and it is statistically significant against at least one alternative.`);
  items.push(`Hybrid what-if: simulated from the saved predictions, with no extra model calls. The confidence cut-off was tuned on the same 30 labeled reviews.`);
  if (D.uncompleted && D.uncompleted.length) items.push(`${D.uncompleted.length} planned trials were not completed (see the full report).`);
  $("method-list").innerHTML = items.map(i => `<li>${i}</li>`).join("");
}

/* ---------- nav highlight ---------- */
function setupNav() {
  const links = [...document.querySelectorAll(".seg a:not(.brand)")];
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return;
    links.forEach(a => {
      const on = a.getAttribute("href") === "#" + e.target.id;
      a.classList.toggle("active", on);
    });
  }), {rootMargin: "-45% 0px -50% 0px"});
  document.querySelectorAll("section.sec").forEach(s => io.observe(s));
}

// ---------- demo player ----------
(() => {
  const v = document.getElementById("demo-video");
  if (!v) return;
  const player = document.getElementById("player"), track = document.getElementById("track"),
    fill = document.getElementById("fill"), time = document.getElementById("time"), chapWrap = document.getElementById("chapters");
  const CH = [["Intro", 0], ["Import reviews", 5.1], ["Analyze", 33.5], ["Priorities & Jira", 62.5],
    ["Compare models", 105], ["Run it yourself", 121.7]];
  const fmt = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  const dur = () => v.duration || 126.3;
  const btns = CH.map(([label, t]) => {
    const b = document.createElement("button");
    b.innerHTML = `<span>${fmt(t)}</span>${label}`;
    b.addEventListener("click", () => { v.currentTime = t; v.play(); });
    chapWrap.appendChild(b);
    return b;
  });
  const drawSegs = () => {
    document.getElementById("segs").innerHTML = CH.slice(1).map(([, t]) => `<i style="left:${(t / dur()) * 100}%"></i>`).join("");
  };
  drawSegs(); v.addEventListener("loadedmetadata", drawSegs);
  const toggle = () => (v.paused ? v.play() : v.pause());
  document.getElementById("big-play").addEventListener("click", e => { e.stopPropagation(); v.play(); });
  document.getElementById("pp").addEventListener("click", toggle);
  v.addEventListener("click", toggle);
  v.addEventListener("play", () => player.classList.add("playing"));
  v.addEventListener("pause", () => player.classList.remove("playing"));
  v.addEventListener("timeupdate", () => {
    const t = v.currentTime, p = (t / dur()) * 100;
    fill.style.width = p + "%"; track.setAttribute("aria-valuenow", Math.round(p));
    time.textContent = `${fmt(t)} / ${fmt(dur())}`;
    let k = 0; CH.forEach(([, s], i) => { if (t >= s - 0.05) k = i; });
    btns.forEach((b, i) => b.classList.toggle("on", i === k && (t > 0 || !v.paused)));
  });
  const seekAt = x => { const r = track.getBoundingClientRect(); v.currentTime = Math.max(0, Math.min(1, (x - r.left) / r.width)) * dur(); };
  let drag = false;
  track.addEventListener("pointerdown", e => { drag = true; track.setPointerCapture(e.pointerId); seekAt(e.clientX); });
  track.addEventListener("pointermove", e => drag && seekAt(e.clientX));
  track.addEventListener("pointerup", () => { drag = false; });
  track.addEventListener("keydown", e => {
    if (e.key === "ArrowRight") v.currentTime = Math.min(dur(), v.currentTime + 5);
    if (e.key === "ArrowLeft") v.currentTime = Math.max(0, v.currentTime - 5);
    if (e.key === " ") { e.preventDefault(); toggle(); }
  });
  document.getElementById("fs").addEventListener("click", () => {
    const st = player.querySelector(".stage");
    if (document.fullscreenElement) document.exitFullscreen();
    else if (st.requestFullscreen) st.requestFullscreen();
    else if (v.webkitEnterFullscreen) v.webkitEnterFullscreen();
  });
  document.querySelectorAll(".copy").forEach(b => b.addEventListener("click", async () => {
    const txt = document.getElementById(b.dataset.copy).textContent;
    try { await navigator.clipboard.writeText(txt); b.textContent = "Copied"; } catch { b.textContent = "Select and copy"; }
    setTimeout(() => (b.textContent = "Copy"), 1600);
  }));
})();
