// Language Foundation 004 — decoder-only Transformer, from random weights.
// Token + positional embeddings, causal multi-head self-attention,
// tanh feed-forward layers, residual connections, next-token prediction.
// Real forward AND backpropagation in plain JavaScript (CPU). No pretrained
// weights, no AI API. (No layer-norm in v1 — see README limitations.)
(function (global) {
  'use strict';
  function randn() { let u = 0, v = 0; while (!u) u = Math.random(); while (!v) v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function mat(rows, cols, scale) { const a = new Float32Array(rows * cols); for (let i = 0; i < a.length; i++) a[i] = randn() * scale; return a; }

  class TransformerLM {
    constructor(config) {
      this.config = Object.assign({ vocabSize: 256, dModel: 32, nLayers: 2, nHeads: 4, context: 32, ffSize: 64 }, config || {});
      const c = this.config, d = c.dModel;
      if (d % c.nHeads !== 0) throw new Error('dModel must be divisible by nHeads');
      this.params = [];
      const reg = (name, data) => { const p = { name, data, grad: new Float32Array(data.length) }; this.params.push(p); return p; };
      this.tokEmb = reg('tokEmb', mat(c.vocabSize, d, 0.08));
      this.posEmb = reg('posEmb', mat(c.context, d, 0.04));
      this.layers = [];
      for (let l = 0; l < c.nLayers; l++) {
        const s = 1 / Math.sqrt(d);
        this.layers.push({
          Wq: reg('l' + l + '.Wq', mat(d, d, s)), Wk: reg('l' + l + '.Wk', mat(d, d, s)),
          Wv: reg('l' + l + '.Wv', mat(d, d, s)), Wo: reg('l' + l + '.Wo', mat(d, d, s)),
          W1: reg('l' + l + '.W1', mat(d, c.ffSize, s)), b1: reg('l' + l + '.b1', new Float32Array(c.ffSize)),
          W2: reg('l' + l + '.W2', mat(c.ffSize, d, 1 / Math.sqrt(c.ffSize))), b2: reg('l' + l + '.b2', new Float32Array(d))
        });
      }
      this.Wout = reg('Wout', mat(d, c.vocabSize, 1 / Math.sqrt(d)));
      this.bout = reg('bout', new Float32Array(c.vocabSize));
    }
    paramCount() { return this.params.reduce((n, p) => n + p.data.length, 0); }
    zeroGrads() { for (const p of this.params) p.grad.fill(0); }

    _linear(X, T, inD, W, outD, bias) {
      const Y = new Float32Array(T * outD);
      for (let t = 0; t < T; t++) for (let j = 0; j < outD; j++) {
        let s = bias ? bias[j] : 0;
        for (let i = 0; i < inD; i++) s += X[t * inD + i] * W[i * outD + j];
        Y[t * outD + j] = s;
      }
      return Y;
    }
    // Accumulate grads for Y=XW(+b); return dX.
    _linearBackward(X, T, inD, Wp, outD, bp, dY) {
      const W = Wp.data, dX = new Float32Array(T * inD);
      for (let t = 0; t < T; t++) for (let j = 0; j < outD; j++) {
        const g = dY[t * outD + j];
        if (bp) bp.grad[j] += g;
        for (let i = 0; i < inD; i++) {
          Wp.grad[i * outD + j] += X[t * inD + i] * g;
          dX[t * inD + i] += W[i * outD + j] * g;
        }
      }
      return dX;
    }

    forward(ids) {
      const c = this.config, d = c.dModel, dh = d / c.nHeads, T = Math.min(ids.length, c.context);
      ids = ids.slice(ids.length - T);
      let X = new Float32Array(T * d);
      for (let t = 0; t < T; t++) for (let j = 0; j < d; j++)
        X[t * d + j] = this.tokEmb.data[ids[t] * d + j] + this.posEmb.data[t * d + j];
      const caches = [];
      for (const L of this.layers) {
        const Q = this._linear(X, T, d, L.Wq.data, d), K = this._linear(X, T, d, L.Wk.data, d), V = this._linear(X, T, d, L.Wv.data, d);
        const A = new Float32Array(c.nHeads * T * T), C = new Float32Array(T * d);
        const scale = 1 / Math.sqrt(dh);
        for (let h = 0; h < c.nHeads; h++) for (let i = 0; i < T; i++) {
          let max = -Infinity; const scores = new Float32Array(i + 1);
          for (let j = 0; j <= i; j++) { // causal: only past + self
            let s = 0; for (let k = 0; k < dh; k++) s += Q[i * d + h * dh + k] * K[j * d + h * dh + k];
            scores[j] = s * scale; if (scores[j] > max) max = scores[j];
          }
          let sum = 0; for (let j = 0; j <= i; j++) { scores[j] = Math.exp(scores[j] - max); sum += scores[j]; }
          for (let j = 0; j <= i; j++) {
            const a = scores[j] / sum; A[(h * T + i) * T + j] = a;
            for (let k = 0; k < dh; k++) C[i * d + h * dh + k] += a * V[j * d + h * dh + k];
          }
        }
        const O = this._linear(C, T, d, L.Wo.data, d);
        const R1 = new Float32Array(T * d); for (let i = 0; i < T * d; i++) R1[i] = X[i] + O[i];
        const Fpre = this._linear(R1, T, d, L.W1.data, c.ffSize, L.b1.data);
        const F = new Float32Array(Fpre.length); for (let i = 0; i < F.length; i++) F[i] = Math.tanh(Fpre[i]);
        const F2 = this._linear(F, T, c.ffSize, L.W2.data, d, L.b2.data);
        const R2 = new Float32Array(T * d); for (let i = 0; i < T * d; i++) R2[i] = R1[i] + F2[i];
        caches.push({ X, Q, K, V, A, C, R1, F });
        X = R2;
      }
      const logits = this._linear(X, T, d, this.Wout.data, c.vocabSize, this.bout.data);
      return { logits, T, ids, caches, finalX: X };
    }

    // Cross-entropy next-token loss; if train=true also fills .grad via backprop.
    loss(ids, targets, train) {
      const c = this.config, d = c.dModel, dh = d / c.nHeads;
      const fwd = this.forward(ids), T = fwd.T, V = c.vocabSize;
      const dLogits = new Float32Array(T * V);
      let total = 0;
      for (let t = 0; t < T; t++) {
        let max = -Infinity; for (let j = 0; j < V; j++) max = Math.max(max, fwd.logits[t * V + j]);
        let sum = 0; const exps = new Float32Array(V);
        for (let j = 0; j < V; j++) { exps[j] = Math.exp(fwd.logits[t * V + j] - max); sum += exps[j]; }
        const target = targets[t];
        total += -Math.log(Math.max(1e-12, exps[target] / sum));
        if (train) for (let j = 0; j < V; j++) dLogits[t * V + j] = (exps[j] / sum - (j === target ? 1 : 0)) / T;
      }
      const avg = total / T;
      if (!train) return avg;
      this.zeroGrads();
      let dX = this._linearBackward(fwd.finalX, T, d, this.Wout, V, this.bout, dLogits);
      for (let li = this.layers.length - 1; li >= 0; li--) {
        const L = this.layers[li], cache = fwd.caches[li];
        // FFN branch: R2 = R1 + F2
        const dF = this._linearBackward(cache.F, T, c.ffSize, L.W2, d, L.b2, dX);
        for (let i = 0; i < dF.length; i++) dF[i] *= (1 - cache.F[i] * cache.F[i]);
        const dR1 = this._linearBackward(cache.R1, T, d, L.W1, c.ffSize, L.b1, dF);
        for (let i = 0; i < dR1.length; i++) dR1[i] += dX[i]; // residual
        // Attention output: R1 = X + C Wo
        const dC = this._linearBackward(cache.C, T, d, L.Wo, d, null, dR1);
        const dQ = new Float32Array(T * d), dK = new Float32Array(T * d), dV = new Float32Array(T * d);
        const scale = 1 / Math.sqrt(dh);
        for (let h = 0; h < c.nHeads; h++) {
          const dA = new Float32Array(T * T);
          for (let i = 0; i < T; i++) for (let j = 0; j <= i; j++) {
            const a = cache.A[(h * T + i) * T + j];
            for (let k = 0; k < dh; k++) {
              dA[i * T + j] += dC[i * d + h * dh + k] * cache.V[j * d + h * dh + k];
              dV[j * d + h * dh + k] += a * dC[i * d + h * dh + k];
            }
          }
          for (let i = 0; i < T; i++) {
            let weighted = 0; for (let j = 0; j <= i; j++) weighted += dA[i * T + j] * cache.A[(h * T + i) * T + j];
            for (let j = 0; j <= i; j++) {
              const ds = cache.A[(h * T + i) * T + j] * (dA[i * T + j] - weighted) * scale;
              for (let k = 0; k < dh; k++) {
                dQ[i * d + h * dh + k] += ds * cache.K[j * d + h * dh + k];
                dK[j * d + h * dh + k] += ds * cache.Q[i * d + h * dh + k];
              }
            }
          }
        }
        dX = dR1.slice();
        for (const [dp, Wp] of [[dQ, L.Wq], [dK, L.Wk], [dV, L.Wv]]) {
          const part = this._linearBackward(cache.X, T, d, Wp, d, null, dp);
          for (let i = 0; i < dX.length; i++) dX[i] += part[i];
        }
      }
      for (let t = 0; t < T; t++) for (let j = 0; j < d; j++) {
        this.tokEmb.grad[fwd.ids[t] * d + j] += dX[t * d + j];
        this.posEmb.grad[t * d + j] += dX[t * d + j];
      }
      return avg;
    }

    nextLogits(ids) {
      const f = this.forward(ids), V = this.config.vocabSize;
      return f.logits.slice((f.T - 1) * V, f.T * V);
    }
    serialize() {
      const weights = {};
      for (const p of this.params) weights[p.name] = Array.from(p.data);
      return { config: this.config, weights };
    }
    static deserialize(data) {
      const m = new TransformerLM(data.config);
      for (const p of m.params) {
        const w = data.weights[p.name];
        if (!w || w.length !== p.data.length) throw new Error('Checkpoint weight mismatch: ' + p.name);
        p.data.set(w);
      }
      return m;
    }
  }
  global.TransformerLM = TransformerLM;
  if (typeof module !== 'undefined' && module.exports) module.exports = { TransformerLM };
})(typeof window !== 'undefined' ? window : globalThis);
