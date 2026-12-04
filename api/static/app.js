/* Maqam2Chords web page logic.
   The pure functions (escaping, error text, scoring, HTML for the results) are exported for tests/test_web.py,
   which runs them in Node; init() wires them to the page in the browser. */
(function (root) {
  "use strict";

  const esc = t => String(t ?? "").replace(/[&<>"']/g,
    c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // One readable sentence from any server answer: {"error": "..."}, FastAPI's {"detail": ...}, or nothing.
  function errorText(status, body) {
    if (body && typeof body.error === "string" && body.error) return body.error;
    if (body && typeof body.detail === "string" && body.detail) return body.detail;
    if (body && Array.isArray(body.detail) && body.detail.length)
      return body.detail.map(d => (d && d.msg) ? String(d.msg) : "invalid value").join("; ");
    return "the server returned no result (" + status + ")";
  }

  // Bar number -> start time ("0:02.67") from the CSV sheet the server returns.
  function startTimes(csv) {
    const out = {};
    String(csv || "").replace(/^﻿/, "").trim().split(/\r?\n/).slice(1).forEach(line => {
      const c = line.split(",");
      if (c.length > 1) out[c[0]] = c[1];
    });
    return out;
  }

  // Compare with a known answer; only bars that have an answer are counted.
  function score(bars, truth) {
    if (!truth || !Array.isArray(truth.chords)) return null;
    const n = Math.min(bars.length, truth.chords.length);
    let exact = 0, in3 = 0;
    for (let i = 0; i < n; i++) {
      const b = bars[i], t = truth.chords[i];
      if (b.chord === t) exact++;
      if ([b.chord, ...(b.alternatives || [])].includes(t)) in3++;
    }
    return { exact, in3, total: n };
  }

  function stat(big, label, cls) {
    return `<div class="stat${cls ? " " + cls : ""}"><b>${esc(big)}</b><span>${esc(label)}</span></div>`;
  }

  function renderSummary(r, sc) {
    let s = stat(r.bars.length, "bars") +
            stat(r.bpm, r.bpm_estimated ? "bpm (estimated)" : "bpm") +
            stat(Math.round((r.voiced_share || 0) * 100) + "%", "beats with singing") +
            stat(r.seconds + " s", "analysis");
    if (sc) s += stat(`${sc.exact}/${sc.total}`, "first chord right", "teal") +
                 stat(`${sc.in3}/${sc.total}`, "right chord among the 3", "teal");
    return s;
  }

  function renderWarnings(r) {
    let h = (r.warnings || []).map(w => `<div class="warn"><b>Warning:</b> ${esc(w)}</div>`).join("");
    if (r.bpm_estimated) h += `<div class="warn">The tempo was estimated from the audio (${esc(r.bpm)} bpm). ` +
      "On real vocals the estimate was often 1.4-2.1x off: give the tempo for reliable bars.</div>";
    return h;
  }

  function renderBars(r, starts, truth) {
    starts = starts || {};
    const answers = truth && Array.isArray(truth.chords) ? truth.chords : null;
    return r.bars.map((b, i) => {
      const cls = b.check ? "bar check" : (!b.sung ? "bar quiet" : "bar");
      const tag = b.check ? '<div class="tag">CHECK</div>' : (!b.sung ? '<div class="tag dim">no singing</div>' : "");
      let ans = "";
      if (answers && i < answers.length) {
        const t = answers[i];
        const how = t === b.chord ? ["exact", "hit"]
                  : (b.alternatives || []).includes(t) ? ["in the alternatives", "near"] : ["missed", "miss"];
        ans = `<div class="answer ${how[1]}">answer ${esc(t)} · ${how[0]}</div>`;
      }
      return `<div class="${cls}"><div class="bartop"><span>bar ${esc(b.bar)}</span>` +
             `<span>${esc(starts[b.bar] || "")}</span></div>` +
             `<div class="chord">${esc(b.chord)}</div>` +
             `<div class="alts">${(b.alternatives || []).map(esc).join(" · ")}</div>${tag}${ans}</div>`;
    }).join("");
  }

  const api = { esc, errorText, startTimes, score, renderSummary, renderWarnings, renderBars };
  if (typeof module !== "undefined" && module.exports) { module.exports = api; return; }
  root.M2C = api;

  // ---------------------------------------------------------------- browser only
  function init() {
    const $ = id => document.getElementById(id);
    let last = null, truth = null;

    function status(msg, isError) {
      $("status").className = isError ? "status error" : "status";
      $("status").textContent = msg || "";
    }
    function busy(b) { $("go").disabled = $("ex").disabled = b; $("drop").classList.toggle("busy", b); }

    async function send(blob, name, bpm, first, num, flags) {
      const fd = new FormData();
      fd.append("file", blob, name);
      if (bpm !== "" && bpm != null) fd.append("bpm", bpm);
      if (first !== "" && first != null) fd.append("first_beat", first);
      fd.append("beats_per_bar", num || 4);
      fd.append("flags", flags === "" || flags == null ? 10 : flags);
      const t0 = performance.now();
      const res = await fetch("analyse", { method: "POST", body: fd });
      const body = await res.json().catch(() => null);
      if (!res.ok || !body || !body.result) throw new Error(errorText(res.status, body));
      body.wall = (performance.now() - t0) / 1000;
      return body;
    }

    function show(j) {
      last = j;
      const r = j.result;
      $("warn").innerHTML = renderWarnings(r);
      $("summary").innerHTML = renderSummary(r, score(r.bars, truth));
      $("bars").innerHTML = renderBars(r, startTimes(j.csv), truth);
      $("maqam").textContent = r.maqam && r.maqam.tonic
        ? `Maqam guess (rule of thumb, not the model): ${r.maqam.name} on ${r.maqam.tonic}` : "";
      $("out").hidden = false;
      status(`Done in ${j.wall.toFixed(1)} s.`);
      $("out").scrollIntoView({ behavior: "smooth", block: "start" });
    }

    async function run(task, msg) {
      busy(true); status(msg);
      try { show(await task()); } catch (e) { status("Error: " + e.message, true); }
      finally { busy(false); }
    }

    function pick(f) {
      if (!f) return;
      $("fname").textContent = f.name;
      $("drop").classList.add("has");
    }

    $("file").addEventListener("change", () => pick($("file").files[0]));
    ["dragenter", "dragover"].forEach(e => $("drop").addEventListener(e, ev => {
      ev.preventDefault(); $("drop").classList.add("over"); }));
    ["dragleave", "drop"].forEach(e => $("drop").addEventListener(e, ev => {
      ev.preventDefault(); $("drop").classList.remove("over"); }));
    $("drop").addEventListener("drop", ev => {
      const f = ev.dataTransfer && ev.dataTransfer.files[0];
      if (f) { const dt = new DataTransfer(); dt.items.add(f); $("file").files = dt.files; pick(f); }
    });

    $("go").onclick = () => {
      const f = $("file").files[0];
      if (!f) { status("Error: choose a vocal recording first", true); return; }
      truth = null;
      run(() => send(f, f.name, $("bpm").value, $("first").value, $("num").value, $("flags").value),
          "Analysing " + f.name + " ... (the first analysis also loads the model)");
    };

    $("ex").onclick = () => run(async () => {
      const t = await (await fetch("example.json")).json();
      const wav = await (await fetch("example.wav")).blob();
      truth = t;
      $("bpm").value = t.bpm; $("first").value = 0; $("num").value = 4;
      return send(wav, "example_vocal.wav", t.bpm, 0, 4, $("flags").value);
    }, "Analysing the example (16 bars, 90 bpm) ...");

    function download(data, name, type) {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([data], { type })); a.download = name; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }
    $("dlmidi").onclick = () => last && download(Uint8Array.from(atob(last.midi_base64), c => c.charCodeAt(0)),
                                                 "chords.mid", "audio/midi");
    $("dlcsv").onclick = () => last && download(last.csv, "chords.csv", "text/csv");

    wave($("wave"));
  }

  // The moving waveform of the slides: a scrolling, voice-like envelope in gold and teal.
  function wave(cv) {
    if (!cv || !cv.getContext) return;
    const ctx = cv.getContext("2d");
    const still = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let t = 0;
    function amp(x) {           // a phrase-like envelope: notes that swell and fade
      return 0.55 * Math.abs(Math.sin(x * 0.011)) * (0.6 + 0.4 * Math.sin(x * 0.047 + 1.3)) +
             0.15 * Math.abs(Math.sin(x * 0.13)) + 0.06;
    }
    function frame() {
      const w = cv.width = cv.clientWidth * devicePixelRatio, h = cv.height = cv.clientHeight * devicePixelRatio;
      ctx.clearRect(0, 0, w, h);
      const step = 5 * devicePixelRatio, bw = 3 * devicePixelRatio;
      const g = ctx.createLinearGradient(0, 0, w, 0);
      g.addColorStop(0, "#3FC1C9"); g.addColorStop(0.5, "#E8B04A"); g.addColorStop(1, "#3FC1C9");
      ctx.fillStyle = g;
      for (let x = 0; x < w; x += step) {
        const a = amp(x / devicePixelRatio + t) * h * 0.9;
        ctx.globalAlpha = 0.35 + 0.65 * Math.min(1, a / (h * 0.5));
        ctx.fillRect(x, (h - a) / 2, bw, Math.max(a, devicePixelRatio));
      }
      t += 1.2;
      if (!still) requestAnimationFrame(frame);
    }
    frame();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})(this);
