/* Image detector tab: the team's DeepSight detectors, one species at a time (lobster E027 / E001,
   Tritonia sea slug E010), served by detector_api.py. Same rules as the original Streamlit app: sliders start at each model's validated "sweet spot", held-out
   sources warn against tuning, and per-image counts are never called a metric. */
"use strict";
(() => {
  const $ = (s) => document.querySelector(s);
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const md = (t) => esc(t).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");  // notes use **bold** only
  const NONE = "";
  let C = null;                 // /api/detector/config for the species on screen
  let st = null;                // current settings (immutable: replaced on every change)
  let upload = null;            // File chosen in "Upload", or null when browsing a source
  let last = null;              // last /detect response
  let seq = 0, timer = 0, started = false, wired = false;

  const model = () => C.models.find((m) => m.id === st.model);
  const hasPre = () => !upload && source().preprocessed.includes(st.image);  // this image has a copy
  const source = () => C.sources[st.source];
  const sweetOf = (m) => m.sweet || { conf: 0.298, iou: 0.7, imgsz: 640, match_iou: 0.5 };
  const fmt = (v) => (+v).toFixed(2);
  const pointRule = () => C.match && C.match.kind === "point";   // agreement by centre distance, not IoU
  const plural = (n) => `${C.animal}${n === 1 ? "" : "s"}`;

  function err(text) { const e = $("#lob-err"); e.textContent = text || ""; e.hidden = !text; }
  function update(changes, run = true) { st = { ...st, ...changes }; renderControls(); if (run) schedule(); }
  function schedule(delay = 120) { clearTimeout(timer); timer = setTimeout(runDetect, delay); }

  function atSweet(m = model()) {
    const sw = sweetOf(m);
    return [["confidence", st.conf, sw.conf], ["NMS IoU", st.iou, sw.iou], ["inference size", st.imgsz, sw.imgsz],
            ...(pointRule() ? [] : [["match IoU", st.match_iou, sw.match_iou]])].filter(([, v, t]) => Math.abs(v - t) > 1e-9).map(([n]) => n);
  }

  function fillSelects() {
    $("#lob-species-sec").hidden = C.species.length < 2;
    $("#lob-species").innerHTML = C.species.map((s) => `<button data-k="${esc(s.key)}" aria-pressed="${s.key === C.key}">${esc(`${s.icon} ${s.label}`.trim())}</button>`).join("");
    $("#lob-pre-wrap").hidden = !C.sources.some((s) => s.preprocessed.length);  // no copies for this species at all
    $("#lob-match-wrap").hidden = pointRule();
    $("#lob-match-note").hidden = !pointRule();
    $("#lob-match-note").textContent = pointRule() ? `Agreement rule: ${C.match.note || `box centre within ${C.match.px} px of a label`}` : "";
    $("#lob-model").innerHTML = C.models.map((m) => `<option value="${esc(m.id)}"${m.present ? "" : " disabled"}>${esc(m.label)}${m.present ? "" : " (checkpoint missing)"}</option>`).join("");
    $("#lob-source").innerHTML = C.sources.map((s) => `<option value="${s.index}">${esc(s.label)} · ${s.images.length}${s.preprocessed.length ? ` (${s.preprocessed.length} preprocessed)` : ""}</option>`).join("");
    $("#lob-imgsz").innerHTML = C.imgsz_choices.map((v) => `<button data-v="${v}">${v}</button>`).join("");
    $("#lob-limits").innerHTML = C.limitations.map((t) => `<li>${esc(t)}</li>`).join("");
  }

  function fillImages() {
    const s = source();
    $("#lob-image").innerHTML = s.images.map((n) => `<option value="${esc(n)}">${s.preprocessed.includes(n) ? "◆ " : ""}${esc(n)}</option>`).join("");
    $("#lob-image").value = st.image;
  }

  function renderControls() {
    const m = model(), s = source(), sw = sweetOf(m);
    $("#lob-model").value = st.model;
    $("#lob-model-desc").textContent = m.description;
    $("#lob-model-scores").textContent = `${m.scores}${m.size_mb ? ` · ${m.size_mb} MB` : ""}`;
    const others = C.models.filter((o) => o.id !== m.id && o.present);
    $("#lob-compare").innerHTML = `<option value="">none</option>` + others.map((o) => `<option value="${esc(o.id)}">${esc(o.label)}</option>`).join("");
    $("#lob-compare").value = others.some((o) => o.id === st.compare) ? st.compare : NONE;
    $("#lob-compare").disabled = !others.length;

    $("#lob-source").value = String(st.source);
    const note = $("#lob-source-note");
    note.className = "callout" + (s.held_out ? " warn" : "");
    note.innerHTML = upload ? `<p><strong>Your upload:</strong> ${esc(upload.name)}. No label file, so nothing here can be called right or wrong.</p>`
                            : `<p>${md(s.error || s.note)}</p>`;
    const pre = hasPre();
    $("#lob-pre").disabled = !pre; $("#lob-pre").checked = pre && st.preprocessed;
    $("#lob-pre-wrap").classList.toggle("off", !pre);
    $("#lob-pre-note").textContent = upload ? "Uploads have no preprocessed copy."
      : !pre ? `No preprocessed copy of this image (${source().preprocessed.length} of ${source().images.length} in this source have one, marked ◆).`
      : st.preprocessed ? `On: the model sees the ${C.preprocessed_name} copy. Labels still apply.` : `Off: original image. A ${C.preprocessed_name} copy exists.`;
    const held = !upload && s.held_out && Math.abs(st.conf - sw.conf) > 1e-9;
    $("#lob-heldout").hidden = !held;
    if (held) $("#lob-heldout").innerHTML = `<p>Confidence is at <strong>${fmt(st.conf)}</strong>, not ${esc(m.recognised || "the model")}'s frozen operating point ${sw.conf}. Looking is fine; <strong>keeping a value found on held-out images is threshold selection on test.</strong> Choose thresholds on val.</p>`;

    for (const [id, key] of [["conf", "conf"], ["iou", "iou"], ["match", "match_iou"]]) {
      if (document.activeElement !== $(`#lob-${id}`)) $(`#lob-${id}`).value = st[key];
      $(`#lob-${id}-v`).textContent = fmt(st[key]);
    }
    $("#lob-conf").title = `Sweet spot ${sw.conf}: ${m.conf_source || ""} Lower finds more ${C.animal}s and invents more.`;
    $("#lob-iou").title = C.iou_source; $("#lob-match").title = C.match_iou_source;
    for (const b of document.querySelectorAll("#lob-imgsz button")) {
      b.setAttribute("aria-pressed", +b.dataset.v === st.imgsz);
      b.title = +b.dataset.v === sw.imgsz ? `Sweet spot: ${m.imgsz_source || ""}` : "Untested size";
    }
    $("#lob-show-conf").checked = st.show_conf; $("#lob-show-truth").checked = st.show_truth;
    const off = atSweet(m);
    $("#lob-sweet").className = off.length ? "warn-line" : "ok-line";
    $("#lob-sweet").textContent = off.length ? `⚠ Not the validated setting: ${off.join(", ")}. Results are observations, not the evaluated configuration.`
                                             : `✓ All sliders at ${m.recognised || "this model"}'s validated sweet spot.`;
  }

  async function runDetect() {
    const s = source();
    if (!upload && !st.image) { showEmpty(s.error || "No images in this source. Upload one instead."); return; }
    const body = new FormData();
    const fields = { species: C.key, model: st.model, compare: st.compare, conf: st.conf, iou: st.iou, imgsz: st.imgsz, match_iou: st.match_iou,
                     show_conf: st.show_conf ? 1 : 0, show_truth: st.show_truth ? 1 : 0, source: st.source, image: st.image,
                     preprocessed: st.preprocessed && hasPre() ? 1 : 0 };
    for (const [k, v] of Object.entries(fields)) body.append(k, v);
    if (upload) body.append("file", upload);
    const mine = ++seq;
    $("#lob-busy").hidden = false;
    try {
      const r = await fetch("/api/detector/detect", { method: "POST", body });
      const j = await r.json().catch(() => ({ error: `Request failed (${r.status})` }));
      if (mine !== seq) return;                        // a newer request is on its way
      if (!r.ok) { err(j.error); return; }
      err(""); last = j; renderResult(j);
    } catch { if (mine === seq) err("The app is not answering. Is it still running?"); }
    finally { if (mine === seq) $("#lob-busy").hidden = true; }
  }

  function showEmpty(text) {
    $("#lob-panels").innerHTML = ""; $("#lob-empty").textContent = text; $("#lob-empty").hidden = false;
    $("#lob-legend").hidden = $("#lob-image-note").hidden = $("#lob-table").hidden = true;
  }

  function renderResult(j) {
    $("#lob-empty").hidden = true;
    $("#lob-panels").innerHTML = j.panels.map((p) => {
      const c = p.counts, counts = c.agree === undefined ? "" : ` · <b>${c.agree}</b> agree · <b>${c.extra}</b> extra · <b>${c.missed}</b> missed`;
      return `<figure><img src="${p.image}" alt="${esc(j.name)} with ${esc(p.model)}'s detections drawn">
        <figcaption><span>${j.preprocessed ? `<span class="pill">PREPROCESSED</span> ` : ""}<b>${esc(p.model)}</b> · conf ≥ ${fmt(p.settings.conf)} · ${p.settings.imgsz} px</span><span><b>${c.detections}</b> detected${counts}</span></figcaption></figure>`;
    }).join("");
    const hasTruth = j.truth !== null;
    $("#lob-legend").hidden = !(hasTruth && j.truth > 0 && st.show_truth);
    const note = $("#lob-image-note");
    const line = `${esc(j.name)}${j.preprocessed ? ` (${esc(C.preprocessed_name)} copy)` : ""} · ${j.width} × ${j.height} px`;
    if (j.truth_error) { note.className = "callout bad"; note.innerHTML = `<p>${line}. Ground truth unavailable: ${esc(j.truth_error)}</p>`; }
    else if (!hasTruth) { note.className = "callout"; note.innerHTML = `<p>${line}. No label file, so nothing here can be called right or wrong. A missing label is not a negative.</p>`; }
    else if (j.truth === 0) { note.className = "callout warn"; note.innerHTML = `<p>${line}. <strong>Confirmed negative</strong> (empty label file): every box drawn on it is a false positive.</p>`; }
    else {
      const rule = pointRule() ? `box centre within ${C.match.px} px of a label` : `match IoU ${fmt(st.match_iou)}`;
      note.className = "callout"; note.innerHTML = `<p>${line} · ${j.truth} labelled ${plural(j.truth)} · counts at ${rule}.</p>`;
    }
    note.hidden = false;

    const c = j.panels[0].counts;
    $("#lob-n").textContent = c.detections;
    for (const k of ["agree", "extra", "missed"]) $(`#lob-${k}`).textContent = c[k] ?? "–";
    bars(j.panels[0].confidences);

    const rows = j.rows, wrap = $("#lob-table");
    wrap.hidden = !rows.length;
    if (rows.length) {
      const cols = ["detection", "confidence", "x1_px", "y1_px", "x2_px", "y2_px", "width_px", "height_px"];
      wrap.innerHTML = `<table class="dets"><thead><tr>${cols.map((k) => `<th>${k.replace("_px", " px")}</th>`).join("")}</tr></thead><tbody>${
        rows.map((r) => `<tr>${cols.map((k) => `<td>${esc(r[k])}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
    }
    $("#lob-csv").disabled = $("#lob-yolo").disabled = !rows.length;
  }

  function bars(confs) {
    const el = $("#lob-bars");
    if (!confs.length) { el.innerHTML = `<p class="note">Nothing above the threshold. Lower it to see what the model considered and rejected; absence here is not evidence that no ${esc(C.animal)} is present.</p>`; return; }
    const W = 300, H = 64, n = confs.length, bw = Math.max(2, Math.min(24, (W - 8) / n - 2));
    const thr = H - 14 - st.conf * (H - 22);
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%">${confs.map((v, i) => {
      const h = v * (H - 22), x = 4 + i * (bw + 2);
      return `<rect x="${x.toFixed(1)}" y="${(H - 14 - h).toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" rx="1.5" fill="var(--ok)"><title>#${i + 1}: ${v.toFixed(3)}</title></rect>`;
    }).join("")}<line x1="4" x2="${W - 4}" y1="${thr}" y2="${thr}" stroke="var(--muted)" stroke-dasharray="3 3"/><text x="4" y="${H - 2}">confidence per detection (line = threshold)</text></svg>`;
  }

  function download(name, text, type) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  function csv(rows) {
    const cols = Object.keys(rows[0]), q = (v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : v);
    return [cols.join(","), ...rows.map((r) => cols.map((k) => q(r[k])).join(","))].join("\n") + "\n";
  }
  const stem = () => last.name.replace(/\.[^.]+$/, "");

  function pickModel(id) {
    const m = C.models.find((x) => x.id === id), sw = sweetOf(m);
    update({ model: id, conf: sw.conf, iou: sw.iou, imgsz: sw.imgsz, match_iou: sw.match_iou, compare: st && st.compare !== id ? st.compare : NONE });
  }
  function pickSource(i) {
    upload = null; $("#lob-file").value = "";
    st = { ...st, source: i, image: C.sources[i].images[0] || "" };
    fillImages(); update({});
  }
  function stepImage(d) {
    const list = source().images; if (!list.length) return;
    upload = null; $("#lob-file").value = "";
    const i = (list.indexOf(st.image) + d + list.length) % list.length;
    st = { ...st, image: list[i] }; $("#lob-image").value = st.image; update({});
  }

  function wire() {
    $("#lob-species").onclick = (e) => { const b = e.target.closest("button"); if (b && b.dataset.k !== C.key) load(b.dataset.k); };
    $("#lob-model").onchange = (e) => pickModel(e.target.value);
    $("#lob-compare").onchange = (e) => update({ compare: e.target.value });
    $("#lob-source").onchange = (e) => pickSource(+e.target.value);
    $("#lob-image").onchange = (e) => { upload = null; $("#lob-file").value = ""; update({ image: e.target.value }); };
    $("#lob-prev").onclick = () => stepImage(-1); $("#lob-next").onclick = () => stepImage(1);
    $("#lob-file").onchange = (e) => { const f = e.target.files[0]; if (f) { upload = f; update({}); } };
    for (const [id, key] of [["conf", "conf"], ["iou", "iou"], ["match", "match_iou"]]) {
      $(`#lob-${id}`).oninput = (e) => { $(`#lob-${id}-v`).textContent = fmt(e.target.value); };
      $(`#lob-${id}`).onchange = (e) => update({ [key]: +e.target.value });
    }
    $("#lob-imgsz").onclick = (e) => { const b = e.target.closest("button"); if (b) update({ imgsz: +b.dataset.v }); };
    $("#lob-pre").onchange = (e) => update({ preprocessed: e.target.checked });
    $("#lob-show-conf").onchange = (e) => update({ show_conf: e.target.checked });
    $("#lob-show-truth").onchange = (e) => update({ show_truth: e.target.checked });
    $("#lob-reset").onclick = () => { const sw = sweetOf(model()); update({ conf: sw.conf, iou: sw.iou, imgsz: sw.imgsz, match_iou: sw.match_iou }); };
    $("#lob-csv").onclick = () => last && download(`${stem()}_detections.csv`, csv(last.rows), "text/csv");
    $("#lob-yolo").onclick = () => last && download(`${stem()}.txt`, last.yolo, "text/plain");
    document.addEventListener("keydown", (e) => {
      if ($("#view-lobster").hidden || e.target.matches("input,select,textarea")) return;
      if (e.key === "ArrowLeft") stepImage(-1);
      if (e.key === "ArrowRight") stepImage(1);
    });
  }

  /* Load one species: its models, sources and limitations, then start at its first model's sweet spot. */
  async function load(key) {
    let next;
    try {
      const r = await fetch(`/api/detector/config${key ? `?species=${encodeURIComponent(key)}` : ""}`);
      next = await r.json();
      if (!r.ok) throw new Error(next.error || `Request failed (${r.status})`);
    } catch (e) { showEmpty(`The image detector could not start: ${e.message}`); return; }
    C = next; upload = null; last = null; seq++; $("#lob-file").value = ""; err("");
    try { localStorage.setItem("deepsight-species", C.key); } catch { /* private window */ }
    $("#lob-csv").disabled = $("#lob-yolo").disabled = true;
    const first = C.models.find((m) => m.present);
    if (!first) { fillSelects(); showEmpty(`No ${C.label} checkpoint found. Put its weights in tritonia/live/detector/weights/.`); return; }
    fillSelects();
    if (!wired) { wire(); wired = true; }
    const src = Math.max(0, C.sources.findIndex((s) => !s.held_out && s.images.length));
    st = { model: first.id, compare: NONE, source: src, image: C.sources[src].images[0] || "", show_conf: true, show_truth: true, preprocessed: false,
           conf: 0, iou: 0, imgsz: 0, match_iou: 0 };
    fillImages(); pickModel(first.id);
    headerLine();
  }

  function headerLine() { if (!$("#view-lobster").hidden && C && st) $("#model-line").textContent = `${C.icon} ${model().label} · CPU`; }
  function savedSpecies() { try { return localStorage.getItem("deepsight-species") || ""; } catch { return ""; } }

  window.Detector = {
    activate() {
      headerLine();
      if (!started) { started = true; load(savedSpecies()).then(headerLine); }
    },
  };
})();
