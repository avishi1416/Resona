// In-browser inference for the static (serverless) demo: a JavaScript port of demo/features.py
// (log-mel + prepare) and the window-averaged softmax of demo/server.py, run with ONNX Runtime Web.
// tests/test_demo.py checks prepare() against the Python version with Node.
(function () {
  const SR = 16000, N_FFT = 1024, HOP = 375, N_MELS = 64, N_FRAMES = 128, TOP_DB = 80;
  const WINDOW = SR * 3, MIN_RMS = 0.003, SILENT_RATIO = 0.25;
  const EMOTIONS = ["anger", "disgust", "fear", "happy", "neutral", "sad"];

  function fixLength(y) {  // centred zero-pad or centre-crop to 3 s
    const out = new Float64Array(WINDOW);
    if (y.length >= WINDOW) { const s = Math.floor((y.length - WINDOW) / 2); out.set(y.subarray(s, s + WINDOW)); }
    else out.set(y, Math.floor((WINDOW - y.length) / 2));
    return out;
  }

  function windows(y) {
    const n = Math.max(1, Math.ceil(y.length / WINDOW)), w = [];
    for (let i = 0; i < n; i++) w.push(fixLength(y.subarray(i * WINDOW, (i + 1) * WINDOW)));
    return w;
  }

  // In-place iterative radix-2 FFT (N = 1024).
  const HANN = Float64Array.from({ length: N_FFT }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N_FFT));
  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const a = i + k, b = a + len / 2;
          const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
          [cr, ci] = [cr * wr - ci * wi, cr * wi + ci * wr];
        }
      }
    }
  }

  // 3 s window -> (64 x 128) log-mel dB, row-major. Matches demo/features.log_mel.
  function logMel(y, melFb) {
    const padded = new Float64Array(y.length + N_FFT);
    padded.set(y, N_FFT / 2);
    const nFrames = 1 + Math.floor((padded.length - N_FFT) / HOP), nBins = N_FFT / 2 + 1;
    const db = new Float64Array(N_MELS * nFrames);
    const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT), pow = new Float64Array(nBins);
    for (let t = 0; t < nFrames; t++) {
      for (let i = 0; i < N_FFT; i++) { re[i] = padded[t * HOP + i] * HANN[i]; im[i] = 0; }
      fft(re, im);
      for (let k = 0; k < nBins; k++) pow[k] = re[k] * re[k] + im[k] * im[k];
      for (let m = 0; m < N_MELS; m++) {
        let s = 0;
        for (let k = 0; k < nBins; k++) s += melFb[m * nBins + k] * pow[k];
        db[m * nFrames + t] = 10 * Math.log10(Math.max(1e-10, s));
      }
    }
    let max = -Infinity; for (const v of db) if (v > max) max = v;
    const out = new Float64Array(N_MELS * N_FRAMES);
    for (let m = 0; m < N_MELS; m++)
      for (let t = 0; t < N_FRAMES; t++) out[m * N_FRAMES + t] = Math.max(db[m * nFrames + Math.min(t, nFrames - 1)], max - TOP_DB);
    return out;
  }

  const rms = (w) => Math.sqrt(w.reduce((a, v) => a + v * v, 0) / w.length);
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;

  // Waveform -> array of normalised Float32Array(64*128) windows, or null if there is no voice.
  // Same calibration as demo/features.prepare: loudest window to the training level, pauses dropped.
  function prepare(y, melFb, stats) {
    const wins = windows(y), r = wins.map(rms), rmax = Math.max(...r);
    if (rmax < MIN_RMS) return null;
    const statMean = mean(stats.subarray(0, N_MELS));
    const gain = 10 ** ((statMean - mean(logMel(wins[r.indexOf(rmax)], melFb))) / 20);
    return wins.filter((_, i) => r[i] >= rmax * SILENT_RATIO).map((w) => {
      const X = logMel(w.map((v) => v * gain), melFb), out = new Float32Array(X.length);
      for (let m = 0; m < N_MELS; m++)
        for (let t = 0; t < N_FRAMES; t++)
          out[m * N_FRAMES + t] = (X[m * N_FRAMES + t] - stats[m]) / stats[N_MELS + m];
      return out;
    });
  }

  let assets = null;
  async function load(base) {
    const f32 = async (p) => new Float32Array(await (await fetch(base + p)).arrayBuffer());
    const [melFb, stats, session] = await Promise.all([f32("mel_fb.bin"), f32("norm_stats.bin"),
      ort.InferenceSession.create(base + "resona_cnn.onnx", { executionProviders: ["wasm"] })]);
    return { melFb, stats, session };
  }

  // Same response shape as POST /predict (no Grad-CAM in the browser).
  async function predict(pcm16k) {
    assets = assets || await load("model/");
    const t0 = performance.now();
    const X = prepare(pcm16k, assets.melFb, assets.stats);
    if (!X) throw new Error("No voice detected. Speak closer to the microphone.");
    const probs = new Array(6).fill(0);
    for (const x of X) {
      const out = await assets.session.run({ logmel: new ort.Tensor("float32", x, [1, 1, N_MELS, N_FRAMES]) });
      const l = Array.from(out.logits.data), mx = Math.max(...l), e = l.map((v) => Math.exp(v - mx)), s = e.reduce((a, b) => a + b);
      e.forEach((v, i) => (probs[i] += v / s / X.length));
    }
    const top = probs.indexOf(Math.max(...probs));
    return { probs: Object.fromEntries(EMOTIONS.map((e, i) => [e, probs[i]])), top: EMOTIONS[top], confidence: probs[top],
      windows: X.length, gradcam: null, device: "BROWSER", latency_ms: performance.now() - t0 };
  }

  const api = { prepare, logMel, predict };
  if (typeof module !== "undefined") module.exports = api; else window.ResonaBrowser = api;
})();
