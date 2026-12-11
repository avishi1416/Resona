// Resona demo front end: record -> 16 kHz WAV -> POST /predict -> show the verdict.
const EMOTIONS = ["anger", "disgust", "fear", "happy", "neutral", "sad"];
const RING = 2 * Math.PI * 60;     // circumference of the r=60 arc
const SHINE = 2 * Math.PI * 63;
const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

let maxSeconds = 10;
let rec = null;            // active recording state
let levels = new Array(64).fill(0);  // waveform bar history (0..1)

// ---------- theme ----------
const themeSel = $("theme");
themeSel.value = new URLSearchParams(location.search).get("theme") || localStorage.getItem("resona-theme") || "dark";
document.documentElement.dataset.theme = themeSel.value;
themeSel.addEventListener("change", () => {
  document.documentElement.dataset.theme = themeSel.value;
  localStorage.setItem("resona-theme", themeSel.value);
  drawWave();
});

// ---------- static UI ----------
$("bars").innerHTML = EMOTIONS.map((e) => `
  <li data-e="${e}"><span class="name">${e}</span>
  <span class="track16"><span class="fill" style="background: var(--${e})"></span></span>
  <span class="val">—</span></li>`).join("");
$("heat").innerHTML = "<span></span>".repeat(32);

document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
  if (rec) return;
  document.querySelectorAll(".tab").forEach((t) => { t.classList.remove("selected"); t.setAttribute("aria-selected", "false"); });
  tab.classList.add("selected"); tab.setAttribute("aria-selected", "true");
  maxSeconds = Number(tab.dataset.len);
  setTime(0);
}));

const fmt = (s) => `00:${String(Math.floor(s)).padStart(2, "0")}`;
function setTime(s) { $("timecode").textContent = `${fmt(s)} / ${fmt(maxSeconds)}`; }

function setSteps(state) {  // state: {capture: "done"|"active"|"", ...}
  document.querySelectorAll("#steps li").forEach((li) => { li.className = state[li.dataset.step] || ""; });
}

// Static build (Hugging Face static Space): the model runs in the browser, see browser_model.js.
const BROWSER = typeof window.ResonaBrowser !== "undefined";
if (BROWSER) setDevice("BROWSER");
else fetch("/api/info").then((r) => r.json()).then((i) => setDevice(i.device)).catch(() => {});
function setDevice(d) {
  $("deviceText").textContent = d || "NO MODEL";
  $("device").classList.toggle("npu", d === "NPU");
}

// ---------- waveform ----------
function drawWave() {
  const c = $("wave"), dpr = window.devicePixelRatio || 1;
  c.width = c.clientWidth * dpr; c.height = c.clientHeight * dpr;
  const g = c.getContext("2d"), n = levels.length, w = c.width / n;
  g.clearRect(0, 0, c.width, c.height);
  g.fillStyle = rec ? css("--accent") : css("--line");
  levels.forEach((v, i) => {
    const h = Math.max(2 * dpr, v * c.height);
    g.beginPath();
    g.roundRect(i * w + w * 0.25, (c.height - h) / 2, w * 0.5, h, w * 0.25);
    g.fill();
  });
}
window.addEventListener("resize", drawWave);
drawWave();

// ---------- recording ----------
$("mic").addEventListener("click", () => (rec ? stop() : start()));

async function start() {
  $("error").textContent = "";
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: true, autoGainControl: true } });
  } catch (e) {
    $("error").textContent = "Microphone access was blocked. Allow it in the browser and try again.";
    return;
  }
  const ctx = new AudioContext();
  const src = ctx.createMediaStreamSource(stream);
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 1024;
  // shortcut: ScriptProcessorNode is deprecated but works in every browser; move to AudioWorklet if it is removed.
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  const chunks = [];
  proc.onaudioprocess = (ev) => chunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
  src.connect(analyser); src.connect(proc); proc.connect(ctx.destination);

  rec = { stream, ctx, analyser, proc, chunks, t0: performance.now(), buf: new Float32Array(analyser.fftSize) };
  document.body.classList.add("recording");
  $("mic").setAttribute("aria-pressed", "true"); $("mic").setAttribute("aria-label", "Stop recording");
  document.querySelectorAll(".tab").forEach((t) => (t.disabled = true));
  setSteps({ capture: "active" });
  levels.fill(0);
  tick();
}

function tick() {
  if (!rec) return;
  const s = (performance.now() - rec.t0) / 1000;
  setTime(Math.min(s, maxSeconds));
  rec.analyser.getFloatTimeDomainData(rec.buf);
  const rms = Math.sqrt(rec.buf.reduce((a, v) => a + v * v, 0) / rec.buf.length);
  levels.push(Math.min(1, rms * 6)); levels.shift();
  drawWave();
  if (s >= maxSeconds) return stop();  // auto-stop at the chosen length
  requestAnimationFrame(tick);
}

async function stop() {
  const r = rec; rec = null;
  r.proc.disconnect(); r.stream.getTracks().forEach((t) => t.stop());
  document.body.classList.remove("recording");
  $("mic").setAttribute("aria-pressed", "false"); $("mic").setAttribute("aria-label", "Start recording");
  document.querySelectorAll(".tab").forEach((t) => (t.disabled = false));
  drawWave();

  const total = r.chunks.reduce((a, c) => a + c.length, 0);
  const raw = new Float32Array(total);
  let o = 0; for (const c of r.chunks) { raw.set(c, o); o += c.length; }
  const sr = r.ctx.sampleRate;
  r.ctx.close();
  const trimmed = raw.subarray(0, Math.min(raw.length, Math.round(maxSeconds * sr)));
  if (trimmed.length < sr * 0.5) { setSteps({}); $("error").textContent = "Too short — hold on for at least half a second."; return; }

  setSteps({ capture: "done", spectrogram: "active" });
  const pcm16k = await resample(trimmed, sr, 16000);
  setSteps({ capture: "done", spectrogram: "done", model: "active" });
  try {
    let out;
    if (BROWSER) out = await window.ResonaBrowser.predict(pcm16k);
    else {
      const res = await fetch("/predict", { method: "POST", headers: { "Content-Type": "audio/wav" }, body: encodeWav(pcm16k, 16000) });
      out = await res.json();
      if (!res.ok) throw new Error(out.detail || res.statusText);
    }
    setSteps({ capture: "done", spectrogram: "done", model: "done", verdict: "active" });
    show(out);
    setSteps({ capture: "done", spectrogram: "done", model: "done", verdict: "done" });
  } catch (e) {
    setSteps({ capture: "done", spectrogram: "done" });
    $("error").textContent = `Could not analyse the recording: ${e.message}`;
  }
}

// Browser-quality resampling via an offline audio graph (includes anti-alias filtering).
async function resample(samples, fromRate, toRate) {
  const off = new OfflineAudioContext(1, Math.ceil(samples.length * toRate / fromRate), toRate);
  const buf = off.createBuffer(1, samples.length, fromRate);
  buf.copyToChannel(samples, 0);
  const s = off.createBufferSource(); s.buffer = buf; s.connect(off.destination); s.start();
  return (await off.startRendering()).getChannelData(0);
}

// 16-bit PCM mono WAV
function encodeWav(samples, rate) {
  const b = new ArrayBuffer(44 + samples.length * 2), v = new DataView(b);
  const str = (o, s) => [...s].forEach((ch, i) => v.setUint8(o + i, ch.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); str(8, "WAVE");
  str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, samples.length * 2, true);
  samples.forEach((x, i) => v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x)) * 0x7fff, true));
  return b;
}

// ---------- results ----------
function show(out) {
  const color = `var(--${out.top})`;
  document.querySelector(".results").style.setProperty("--arc", color);
  $("pct").textContent = `${Math.round(out.confidence * 100)}%`;
  $("emotion").textContent = out.top;
  $("arc").style.strokeDashoffset = RING * (1 - out.confidence);
  $("arcGlow").style.strokeDashoffset = RING * (1 - out.confidence);
  $("arcShine").style.strokeDashoffset = SHINE * (1 - out.confidence);
  document.querySelectorAll("#bars li").forEach((li) => {
    const p = out.probs[li.dataset.e];
    li.querySelector(".fill").style.width = `${p * 100}%`;
    li.querySelector(".val").textContent = `${Math.round(p * 100)}%`;
    li.classList.toggle("top", li.dataset.e === out.top);
  });
  $("listen").classList.toggle("hidden", !out.gradcam);
  if (out.gradcam) $("heat").querySelectorAll("span").forEach((c, i) => c.style.setProperty("--v", out.gradcam[i]));
  setDevice(out.device);
  $("latency").textContent = `${Math.round(out.latency_ms)} ms`;
}

// Lets the screenshot check render a result without a microphone: /?demo
if (location.search.includes("demo")) {
  show({ probs: { anger: .08, disgust: .05, fear: .11, happy: .62, neutral: .09, sad: .05 }, top: "happy", confidence: .62,
    windows: 3, gradcam: Array.from({ length: 32 }, (_, i) => +(0.5 + 0.5 * Math.sin(i / 3)).toFixed(2)), device: "CPU", latency_ms: 41 });
  setSteps({ capture: "done", spectrogram: "done", model: "done", verdict: "done" });
  setTime(7);
  levels = levels.map((_, i) => 0.15 + 0.5 * Math.abs(Math.sin(i / 4)));
  drawWave();
}
