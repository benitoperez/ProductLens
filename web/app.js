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
function renderOverview() {
  document.querySelectorAll('[data-k="n_reviews"]').forEach(e => e.textContent = D.dataset.n.toLocaleString());
  $("pipe-legend").innerHTML = ["A", "B", "C"].map(k => pipeChip(k)).join("");
  const h = D.human || {};
  const runs = (D.timing || []).reduce((s, r) => s + (r.trials || 0), 0);
  const kp = [
    ["Reviews analyzed", D.dataset.n.toLocaleString(), Object.entries(D.dataset.by_app).map(([a, n]) => `${a} ${n}`).join(" · ")],
    ["Apps", Object.keys(D.dataset.by_app).length, "unrelated categories"],
    ["Human labels", `${h.n_labeled ?? 0}/${h.n_target ?? 30}`, "blind reference set"],
    ["Timed trials", runs || "Pending", "repeated, warm"],
  ];
  $("kpis").innerHTML = kp.map(([l, v, s]) => `<div class="glass kpi"><div class="l">${esc(l)}</div><div class="v">${v}</div><div class="s">${esc(s)}</div></div>`).join("");
}

/* ---------- findings ---------- */
function renderFindings() {
  const ov = (D.human_eval && D.human_eval.overall) || {};
  const accK = Object.keys(ov).sort((a, b) => ov[b].accuracy - ov[a].accuracy);
  const big = largest(D.timing || []);
  const fast = [...big].sort((a, b) => b.median_throughput - a.median_throughput);
  const costs = D.costs || {};
  const per1k = k => 1000 * ((costs[k].api_usd_per_review || 0) + (costs[k].electricity_usd_per_review_assumed || 0));
  const cheap = Object.keys(costs).sort((a, b) => per1k(a) - per1k(b));
  const missingC = !ov.C;

  const card = (q, k, big, p) => `<div class="glass verdict"><div class="q">${q}</div>` +
    (k ? `<div class="w"><i style="background:${P[k].color}"></i>${esc(pipeName(k))}</div>` : `<div class="w">${PENDING}</div>`) +
    `<div class="big">${big}</div><p>${p}</p></div>`;

  const v1 = accK.length ? card("Most accurate", accK[0], pct(ov[accK[0]].accuracy),
      `${ov[accK[0]].correct} of ${ov[accK[0]].n} human-labeled reviews correct (95% CI ${pct(ov[accK[0]].ci_low)} to ${pct(ov[accK[0]].ci_high)}). ` +
      accK.slice(1).map(k => `${esc(pipeName(k))}: ${pct(ov[k].accuracy)}`).join(", ") + "." + (missingC ? " Claude: pending." : ""))
    : card("Most accurate", null, PENDING, "Needs human labels and predictions.");
  const v2 = fast.length ? card("Fastest", fast[0].pipeline, `${fmt(fast[0].median_throughput, 1)}<small style="font-size:14px;font-weight:500;color:var(--muted)"> reviews/s</small>`,
      `${fast[0].sample_size} reviews in ${fmt(fast[0].median_s, 1)} s (${fast[0].trials === 1 ? "single run" : "median of " + fast[0].trials + " runs"}). ` +
      fast.slice(1).map(r => `${esc(pipeName(r.pipeline))}: ${fmt(r.median_s, 0)} s`).join(", ") + ".")
    : card("Fastest", null, PENDING, "Needs timing trials.");
  const v3 = cheap.length ? card("Cheapest per 1,000 reviews", cheap[0], "$" + fmt(per1k(cheap[0]), per1k(cheap[0]) < 0.01 ? 4 : 2),
      cheap.map(k => `${esc(pipeName(k))}: $${fmt(per1k(k), per1k(k) < 0.01 ? 4 : 2)}` + (k === "C" ? " API" : " electricity (assumed W)")).join(", ") +
      (costs.C ? "." : ". Claude API cost: pending."))
    : card("Cheapest", null, PENDING, "Needs timing or token data.");
  $("verdicts").innerHTML = v1 + v2 + v3;

  let t = "";
  if (accK.length && fast.length) {
    const gap = accK.length > 1 ? 100 * (ov[accK[0]].accuracy - ov[accK[accK.length - 1]].accuracy) : null;
    const speedup = fast.length > 1 ? fast[0].median_throughput / fast[fast.length - 1].median_throughput : null;
    t = `<b>The trade-off:</b> ` + (gap !== null ? `accuracy differed by ${gap.toFixed(0)} points between the best and worst pipeline, ` : "") +
        (speedup ? `while speed differed by about ${speedup >= 10 ? Math.round(speedup) : speedup.toFixed(1)}x. ` : "") +
        `Speed and cost gaps were much larger than quality gaps, so a more expensive model has to earn its place on the specific step where judgment matters. One way to get both is shown below.` +
        (missingC ? ` <span class="pending">Claude results are pending; this sentence will update.</span>` : "");
  } else t = `<b>The trade-off:</b> ${PENDING}`;
  $("tradeoff").innerHTML = t;
  const b = D.basis || {};
  const notes = Object.entries(b).map(([k, v]) => `${pipeName(k)}: topics from ${esc(v.analysis || "n/a")}; accuracy from ${esc(v.accuracy || "n/a")}`);
  $("basis-note").textContent = notes.length ? "Data basis. " + notes.join(". ") + "." : "";
}

/* ---------- hybrid routing ---------- */
function renderHybrid() {
  const H = D.hybrid, el = $("hybrid");
  const cur = H && H.curves && H.curves.C;
  if (!cur || !cur.length) { el.style.display = "none"; return; }
  const bal = H.balanced_example, full = cur[cur.length - 1];
  const money = v => "$" + (v < 0.01 ? v.toFixed(4) : v.toFixed(2));
  const start = Math.max(0, cur.findIndex(r => r.threshold === bal.threshold));
  el.innerHTML = `<h3>Mix them: fast model first, Claude only when it is unsure</h3>
    <p class="sub">The specialized model labels every review and scores how sure it is. Reviews below a confidence cut-off go to Claude.
    You choose the cut-off, so you control how much you spend.</p>
    <div class="hy-grid"><div>
      <div class="hy-stats">
        <div><b id="hy-share"></b><span>of reviews sent to Claude</span></div>
        <div><b id="hy-acc"></b><span>accuracy (30 labels)</span></div>
        <div><b id="hy-cost"></b><span>per 1,000 reviews</span></div>
      </div>
      <input type="range" id="hy-range" min="0" max="${cur.length - 1}" step="1" value="${start}" aria-label="Share of reviews sent to Claude">
      <div class="hy-ticks"><span>Fast model only</span><span>Claude only</span></div>
      <p class="sub" id="hy-msg" style="margin-top:12px"></p>
    </div><div id="hy-chart" class="hy-chart"></div></div>
    <p class="note">One balanced setting: sending the least confident ~${Math.round(100 * bal.share_escalated)}% of reviews to Claude matched Claude's
    ${pct(bal.accuracy)} accuracy on the labeled reviews for about ${money(bal.usd_per_1k)} per 1,000 reviews, versus ${money(full.usd_per_1k)} for Claude alone,
    and ran about ${(bal.reviews_per_s / full.reviews_per_s).toFixed(1)}x faster. Simulated from saved predictions; the cut-off was tuned on the same 30 reviews,
    so treat it as a promising setup to confirm on more labels. Sending unsure reviews to the local LLM instead did not raise accuracy.</p>`;
  const show = i => {
    const r = cur[i];
    $("hy-share").textContent = Math.round(100 * r.share_escalated) + "%";
    $("hy-acc").textContent = pct(r.accuracy);
    $("hy-cost").textContent = money(r.usd_per_1k);
    $("hy-msg").innerHTML = r.share_escalated === 0 ? "Fast model only: cheapest and fastest, least accurate."
      : r.share_escalated === 1 ? "Claude on everything: most accurate, highest cost."
      : (r.threshold === bal.threshold ? `<b>Balanced setting.</b> ` : "") + `Reviews the fast model is less than ${Math.round(100 * r.threshold)}% sure about go to Claude (${r.correct} of ${r.n} labeled reviews correct).`;
    if (window.Plotly && $("hy-chart").data) Plotly.restyle("hy-chart", {x: [[100 * r.share_escalated]], y: [[100 * r.accuracy]]}, [1]);
  };
  plot("hy-chart", [
    {type: "scatter", mode: "lines+markers", x: cur.map(r => 100 * r.share_escalated), y: cur.map(r => 100 * r.accuracy),
      line: {color: P.C.color, width: 2, shape: "hv"}, marker: {size: 6, color: P.C.color},
      customdata: cur.map(r => money(r.usd_per_1k)), hovertemplate: "%{x:.0f}% to Claude: %{y:.0f}% accurate, %{customdata}/1k<extra></extra>"},
    {type: "scatter", mode: "markers", x: [100 * cur[start].share_escalated], y: [100 * cur[start].accuracy],
      marker: {size: 15, color: "rgba(255,255,255,.95)", line: {color: P.C.color, width: 3}}, hoverinfo: "skip"}],
    {showlegend: false, margin: {l: 48, r: 14, t: 8, b: 42},
     xaxis: Object.assign({}, LAYOUT.xaxis, {title: "% of reviews sent to Claude", range: [-3, 103]}),
     yaxis: Object.assign({}, LAYOUT.yaxis, {title: "Accuracy (%)", range: [75, 103]})});
  $("hy-range").oninput = e => show(+e.target.value);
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
  $("app-switch").innerHTML = apps.map(a => `<button role="tab" data-app="${a}">${esc(D.apps[a] ? D.apps[a].name : a)}</button>`).join("");
  $("pipe-switch").innerHTML = pipes.map(k => `<button role="tab" data-pipe="${k}">${esc(pipeName(k))}</button>`).join("");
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
  $("opp-list").innerHTML = o.top.map((r, i) => {
    const q = (r.quotes || []).map(x => `<blockquote>${esc(x.text)}<small>Google Play review · ${esc(x.date)}</small></blockquote>`).join("");
    const kw = (r.keywords || []).length ? `<div class="kw">${r.keywords.map(k => `<span>${esc(k)}</span>`).join("")}</div>` : "";
    return `<details class="glass opp"${i === 0 ? " open" : ""}><summary>
      <span class="rk">${r.rank}</span>
      <span><span class="nm">${esc(r.theme_name)}</span><br><span class="meta">${r.n_reviews} review${r.n_reviews === 1 ? "" : "s"} · ${pct(r.negativity)} negative</span></span>
      <span class="bar"><span style="width:${Math.max(2, r.score)}%;background:${col}"></span></span>
      <span class="sc">${fmt(r.score, 0)}</span></summary>
      <div class="body">
        <div class="comp"><div><div class="l">How common</div><div class="v">${pct(r.share, 1)} of reviews</div></div>
          <div><div class="l">How negative</div><div class="v">${pct(r.negativity)} negative</div></div>
          <div><div class="l">How recent</div><div class="v">${isNum(r.recency) ? pct(r.recency) + " in newest quarter" : "n/a"}</div></div></div>
        ${q || '<p class="note">No quotes available.</p>'}${kw}
      </div></details>`;
  }).join("");
  const s = o.sensitivity_summary || {};
  const leaders = (s.stable_leaders || []);
  $("sens").innerHTML = `<h3>Does the ranking depend on the weights?</h3>
    <p class="sub">We re-ranked these topics under five weightings (baseline, demand-driven, dissatisfaction-driven, emerging-issue-driven, equal).</p>
    <p style="margin:0">${leaders.length ? `In the top 3 under every weighting: <b>${leaders.map(esc).join("</b>, <b>")}</b>. ` : "No topic stayed in the top 3 under every weighting. "}
    On average a topic moved ${fmt(s.mean_rank_range, 1)} places across scenarios (most: ${s.max_rank_range ?? "n/a"}).
    ${o.unassigned_share > 0 ? `${pct(o.unassigned_share)} of reviews had no clear topic and are not ranked.` : ""}</p>`;
}

/* ---------- benchmark ---------- */
const LAYOUT = {
  paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", margin: {l: 48, r: 12, t: 8, b: 44},
  font: {family: "Inter, system-ui, sans-serif", color: "#AEB6C4", size: 12}, showlegend: false,
  xaxis: {gridcolor: "rgba(255,255,255,.06)", zeroline: false}, yaxis: {gridcolor: "rgba(255,255,255,.06)", zeroline: false},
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
        arrayminus: ks.map(k => 100 * (ov[k].accuracy - ov[k].ci_low)), color: "#E6E9EF", thickness: 1.2, width: 6},
      text: ks.map(k => (100 * ov[k].accuracy).toFixed(0) + "%"), textposition: "inside", insidetextanchor: "start", textfont: {color: "#FFFFFF", size: 14},
      hovertemplate: "%{x}: %{y:.0f}%<extra></extra>"}],
      {yaxis: Object.assign({}, LAYOUT.yaxis, {range: [0, 105], title: "Accuracy (%)"})});
  } else pendingBox("ch-acc");
  if (!ov.C) $("ch-acc").insertAdjacentHTML("afterend", `<p class="note">Claude (C): <span class="pending">pending</span>.</p>`);

  const big = largest(D.timing || []);
  if (big.length) {
    plot("ch-thr", [{type: "bar", orientation: "h", y: big.map(r => pipeName(r.pipeline)), x: big.map(r => r.median_throughput),
      marker: {color: big.map(r => P[r.pipeline].color + "B3"), line: {color: big.map(r => P[r.pipeline].color), width: 1}},
      text: big.map(r => r.median_throughput.toFixed(r.median_throughput < 10 ? 2 : 1) + "/s"), textposition: "outside", cliponaxis: false,
      hovertemplate: "%{y}: %{x:.2f} reviews/s<extra></extra>"}],
      {margin: {l: 110, r: 50, t: 8, b: 44}, xaxis: Object.assign({}, LAYOUT.xaxis, {type: "log", dtick: 1, title: `reviews/s at n=${big[0].sample_size}`})});
  } else pendingBox("ch-thr");

  const tt = D.timing || [];
  if (tt.length && new Set(tt.map(r => r.sample_size)).size > 1) {
    const traces = ["A", "B", "C"].filter(k => tt.some(r => r.pipeline === k)).map(k => {
      const g = tt.filter(r => r.pipeline === k).sort((a, b) => a.sample_size - b.sample_size);
      return {type: "scatter", mode: "lines+markers", name: pipeName(k), x: g.map(r => r.sample_size), y: g.map(r => r.median_s),
        line: {color: P[k].color, width: 2.4}, marker: {size: 7},
        error_y: {type: "data", symmetric: false, array: g.map(r => r.max_s - r.median_s), arrayminus: g.map(r => r.median_s - r.min_s), color: P[k].color, thickness: 1, width: 4}};
    });
    plot("ch-size", traces, {showlegend: true, legend: {orientation: "h", y: -0.25}, margin: {l: 48, r: 12, t: 8, b: 70},
      xaxis: Object.assign({}, LAYOUT.xaxis, {title: "reviews"}), yaxis: Object.assign({}, LAYOUT.yaxis, {type: "log", dtick: 1, title: "seconds (log)"})});
  } else pendingBox("ch-size");

  const costs = D.costs || {};
  const rows = ["A", "B", "C"].map(k => {
    if (!costs[k]) return `<tr><td>${pipeChip(k, pipeName(k))}</td><td>${PENDING}</td><td>${PENDING}</td><td></td></tr>`;
    const per = costs[k].api_usd_per_review + costs[k].electricity_usd_per_review_assumed;
    return `<tr><td>${pipeChip(k, pipeName(k))}</td><td>$${fmt(1000 * per, per * 1000 < 0.01 ? 4 : 2)}</td><td>$${fmt(100000 * per, 2)}</td>
      <td class="meta" style="color:var(--muted);font-size:12px">${k === "C" ? "measured tokens" : "assumed " + costs[k].assumptions.watts + " W"}</td></tr>`;
  }).join("");
  $("cost-table").innerHTML = `<div class="tbl"><table><thead><tr><th>Pipeline</th><th>Per 1,000</th><th>Per 100,000 (projected)</th><th>Basis</th></tr></thead><tbody>${rows}</tbody></table></div>
    <p class="note">Local pipelines have no per-token bill, but hardware, power and upkeep are not free.</p>`;

  const sig = (D.human_eval && D.human_eval.significance) || [];
  const boot = Object.fromEntries(((D.human_eval && D.human_eval.bootstrap) || []).map(b => [b.pair, b]));
  const name = s => s.replace(/\b([ABC])\b/g, m => pipeName(m));
  $("sig-table").innerHTML = sig.length ? `<div class="tbl"><table><thead><tr><th>Comparison</th><th>Accuracy gap</th><th>95% CI of gap</th><th>Reviews where they differ</th><th>p (Holm)</th><th>Real difference?</th></tr></thead><tbody>` +
    sig.map(s => { const b = boot[s.pair] || {}; return `<tr><td>${esc(name(s.pair))}</td><td>${isNum(b.diff) ? (100 * b.diff > 0 ? "+" : "") + (100 * b.diff).toFixed(0) + " pts" : PENDING}</td>
      <td>${isNum(b.lo) ? (100 * b.lo).toFixed(0) + " to " + (100 * b.hi).toFixed(0) : PENDING}</td><td>${s.discordant}</td><td>${s.p_holm.toFixed(3)}</td>
      <td>${s.significant_holm ? '<span class="st sup">Yes</span>' : '<span class="st inc">Not shown</span>'}</td></tr>`; }).join("") + `</tbody></table></div>`
    : `<p>${PENDING}</p>`;

  const H = D.hypotheses || {};
  const label = {H1: "Frontier LLM is most accurate", H2: "Specialized ML is fastest", H3: "Specialized ML is cheapest at scale",
    H4: "LLMs handle tricky, mixed reviews better", H5: "Which topics are more useful to a product team"};
  const cls = s => s.startsWith("Supported") ? "sup" : s.startsWith("Not supported") ? "not" : s.startsWith("Pending") ? "pen" : "inc";
  $("hyp").innerHTML = Object.entries(H).map(([h, v]) => `<div class="hyp"><div><span class="st ${cls(v.status)}">${esc(v.status)}</span></div>
    <div><div class="t">${h} · ${esc(label[h] || "")}</div><p>${esc(v.basis)}</p></div></div>`).join("");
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
  const links = [...document.querySelectorAll(".seg a")];
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return;
    links.forEach(a => {
      const on = a.getAttribute("href") === "#" + e.target.id;
      a.classList.toggle("active", on);
      if (on) { const nav = a.parentElement; nav.scrollTo({left: a.offsetLeft - nav.clientWidth / 2 + a.clientWidth / 2, behavior: "smooth"}); }
    });
  }), {rootMargin: "-45% 0px -50% 0px"});
  document.querySelectorAll("section.sec").forEach(s => io.observe(s));
}
