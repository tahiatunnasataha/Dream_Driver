// ---------- turn base64 text back into numbers ----------
function unpack(t) {
  const bin = atob(t.data);                        // base64 -> raw bytes
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return { shape: t.shape, data: new Float32Array(bytes.buffer) };  // bytes -> floats
}

// ---------- nn.Linear: every output = bias + sum of (weight x input) ----------
function linear(x, W, b) {                         // W.shape = [outputs, inputs]
  const [O, I] = W.shape, y = new Float32Array(O);
  for (let o = 0; o < O; o++) {
    let s = b.data[o];
    for (let i = 0; i < I; i++) s += W.data[o * I + i] * x[i];
    y[o] = s;
  }
  return y;
}

// ---------- nn.ConvTranspose2d: each input pixel "stamps" a k x k pattern onto the output ----------
function deconv(x, W, b, stride) {                 // x = {data, C, H, W}, W.shape = [Cin, Cout, k, k]
  const [Ci, Co, k] = W.shape, H = x.H, Wd = x.W;
  const Ho = (H - 1) * stride + k, Wo = (Wd - 1) * stride + k;
  const y = new Float32Array(Co * Ho * Wo);
  for (let ci = 0; ci < Ci; ci++)
    for (let i = 0; i < H; i++)
      for (let j = 0; j < Wd; j++) {
        const v = x.data[(ci * H + i) * Wd + j];
        if (v === 0) continue;                     // after ReLU many inputs are 0: skip them (faster)
        for (let co = 0; co < Co; co++)
          for (let ki = 0; ki < k; ki++)
            for (let kj = 0; kj < k; kj++)
              y[(co * Ho + i * stride + ki) * Wo + j * stride + kj] +=
                v * W.data[((ci * Co + co) * k + ki) * k + kj];
      }
  for (let co = 0; co < Co; co++)
    for (let p = 0; p < Ho * Wo; p++) y[co * Ho * Wo + p] += b.data[co];
  return { data: y, C: Co, H: Ho, W: Wo };
}

const relu = a => { for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0; return a; };
const sigmoid = a => { for (let i = 0; i < a.length; i++) a[i] = 1 / (1 + Math.exp(-a[i])); return a; };

// ---------- the decoder: 32 numbers -> picture (same layers as ConvVAE.decode) ----------
function decode(M, z) {
  const w = M.weights;
  let x = { data: linear(z, w["vae.fc.weight"], w["vae.fc.bias"]), C: 1024, H: 1, W: 1 };
  for (const n of ["0", "2", "4"]) {               // dec.0, dec.2, dec.4 = deconv + ReLU
    x = deconv(x, w[`vae.dec.${n}.weight`], w[`vae.dec.${n}.bias`], 2);
    relu(x.data);
  }
  x = deconv(x, w["vae.dec.6.weight"], w["vae.dec.6.bias"], 2);   // last layer + sigmoid
  return sigmoid(x.data);                          // 3 x 64 x 64, colours 0..1
}

// ---------- one step of nn.LSTM (PyTorch gate order: input, forget, cell, output) ----------
function lstmStep(M, x, h, c) {
  const w = M.weights, H = M.hidden;
  const g1 = linear(x, w["rnn.lstm.weight_ih_l0"], w["rnn.lstm.bias_ih_l0"]);
  const g2 = linear(h, w["rnn.lstm.weight_hh_l0"], w["rnn.lstm.bias_hh_l0"]);
  const sg = v => 1 / (1 + Math.exp(-v));
  const h2 = new Float32Array(H), c2 = new Float32Array(H);
  for (let j = 0; j < H; j++) {
    const i = sg(g1[j] + g2[j]);                   // input gate: how much new info to write
    const f = sg(g1[H + j] + g2[H + j]);           // forget gate: how much old memory to keep
    const g = Math.tanh(g1[2 * H + j] + g2[2 * H + j]); // the new info itself
    const o = sg(g1[3 * H + j] + g2[3 * H + j]);   // output gate: how much memory to show
    c2[j] = f * c[j] + i * g;
    h2[j] = o * Math.tanh(c2[j]);
  }
  return [h2, c2];
}

// ---------- the imagination's full step: (z, action, memory) -> raw mixture numbers ----------
function imagine(M, z, action, mem) {
  const x = new Float32Array(M.z + 3);
  x.set(z); x.set(action, M.z);
  const [h, c] = lstmStep(M, x, mem.h, mem.c);
  const out = linear(h, M.weights["rnn.mdn.weight"], M.weights["rnn.mdn.bias"]);
  return { out, mem: { h, c } };
}

// ---------- seeded random numbers (same seed = same "random" sequence, so replays match) ----------
let seed = 12345;
function setSeed(s) { seed = s >>> 0; }
function rand() {                                  // "mulberry32": a tiny, fast seeded generator
  seed = (seed + 0x6D2B79F5) >>> 0;
  let t = seed;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;    // a number between 0 and 1
}
function randn() {                                 // a random number from a bell curve
  let u = 0; while (u === 0) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

// ---------- pick the next z at temperature tau; also return the 5 probabilities for each number ----------
function sampleNext(M, out, tau) {
  const Z = M.z, K = M.K, z = new Float32Array(Z), pi = new Float32Array(Z * K);
  for (let d = 0; d < Z; d++) {
    const base = d * 3 * K;                        // layout per number: K logits, K means, K log-spreads
    let mx = -Infinity;
    for (let k = 0; k < K; k++) mx = Math.max(mx, out[base + k] / tau);
    let sum = 0;
    for (let k = 0; k < K; k++) { pi[d * K + k] = Math.exp(out[base + k] / tau - mx); sum += pi[d * K + k]; }
    for (let k = 0; k < K; k++) pi[d * K + k] /= sum;          // probabilities that add up to 1
    let r = rand(), pick = K - 1;                  // spin the wheel to choose one future
    for (let k = 0; k < K; k++) { r -= pi[d * K + k]; if (r <= 0) { pick = k; break; } }
    const mu = out[base + K + pick];
    const sig = Math.exp(Math.min(Math.max(out[base + 2 * K + pick], -6), 4));
    z[d] = mu + sig * Math.sqrt(tau) * randn();
  }
  return { z, pi };
}

// ---------- load model.json and unpack every weight ----------
async function loadModel(url) {
  const M = await (await fetch(url)).json();
  for (const k in M.weights) M.weights[k] = unpack(M.weights[k]);
  return M;
}