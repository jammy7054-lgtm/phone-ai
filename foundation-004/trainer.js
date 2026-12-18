// Language Foundation 004 — training loop (CPU JavaScript), Adam optimizer,
// validation loss, checkpoint save/resume including optimizer state.
// WebGPU is DETECTED and reported, but training currently runs on CPU —
// this code never claims GPU training it is not doing.
(function (global) {
  'use strict';
  const TransformerLM = global.TransformerLM || (typeof require !== 'undefined' ? require('./model.js').TransformerLM : null);
  const BPETokenizer = global.BPETokenizer || (typeof require !== 'undefined' ? require('./tokenizer.js').BPETokenizer : null);

  async function detectWebGPU() {
    if (typeof navigator === 'undefined' || !navigator.gpu) return { available: false, reason: 'navigator.gpu not present (browser/iOS version may not support WebGPU)' };
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) return { available: false, reason: 'WebGPU present but no GPU adapter returned' };
      return { available: true, reason: 'WebGPU adapter found. NOTE: Foundation 004 training still runs on CPU in this version; GPU training is not yet implemented.' };
    } catch (e) { return { available: false, reason: 'WebGPU check failed: ' + e.message }; }
  }

  class Trainer {
    constructor(model, tokenizer, options) {
      this.model = model; this.tokenizer = tokenizer;
      this.lr = (options && options.lr) || 0.003;
      this.step = 0; this.epoch = 0; this.history = [];
      this.adamT = 0; this.m = {}; this.v = {};
      for (const p of model.params) { this.m[p.name] = new Float32Array(p.data.length); this.v[p.name] = new Float32Array(p.data.length); }
    }
    _window(ids) {
      const ctx = this.model.config.context;
      if (ids.length <= ctx) throw new Error('Not enough tokens (' + ids.length + ') for context ' + ctx + '. Add more text or reduce context.');
      const start = Math.floor(Math.random() * (ids.length - ctx));
      return { input: ids.slice(start, start + ctx), target: ids.slice(start + 1, start + ctx + 1) };
    }
    trainStep(trainIds) {
      const w = this._window(trainIds);
      const loss = this.model.loss(w.input, w.target, true);
      // gradient clipping by global norm
      let norm = 0; for (const p of this.model.params) for (const g of p.grad) norm += g * g;
      norm = Math.sqrt(norm);
      const clip = norm > 1 ? 1 / norm : 1;
      this.adamT++;
      const b1 = 0.9, b2 = 0.999, eps = 1e-8;
      for (const p of this.model.params) {
        const m = this.m[p.name], v = this.v[p.name];
        for (let i = 0; i < p.data.length; i++) {
          const g = p.grad[i] * clip;
          m[i] = b1 * m[i] + (1 - b1) * g;
          v[i] = b2 * v[i] + (1 - b2) * g * g;
          const mh = m[i] / (1 - Math.pow(b1, this.adamT));
          const vh = v[i] / (1 - Math.pow(b2, this.adamT));
          p.data[i] -= this.lr * mh / (Math.sqrt(vh) + eps);
        }
      }
      this.step++;
      return loss;
    }
    validate(valIds, windows) {
      const ctx = this.model.config.context;
      if (!valIds || valIds.length <= ctx) return null;
      windows = windows || 8;
      let total = 0, n = 0;
      for (let i = 0; i < windows; i++) {
        const start = Math.floor((valIds.length - ctx - 1) * (windows === 1 ? 0 : i / (windows - 1)));
        total += this.model.loss(valIds.slice(start, start + ctx), valIds.slice(start + 1, start + ctx + 1), false);
        n++;
      }
      return total / n;
    }
    async trainSteps(trainIds, valIds, steps, onProgress) {
      let running = 0;
      for (let i = 1; i <= steps; i++) {
        running += this.trainStep(trainIds);
        if (i % 10 === 0 || i === steps) {
          const entry = { step: this.step, trainLoss: running / Math.min(10, i), validationLoss: this.validate(valIds) };
          this.history.push(entry); running = 0;
          if (onProgress) onProgress(entry);
          await new Promise(r => setTimeout(r, 0)); // keep phone UI alive
        }
      }
      return this.history[this.history.length - 1];
    }
    generate(prompt, maxTokens, temperature) {
      temperature = temperature == null ? 0.8 : temperature;
      let ids = this.tokenizer.encode(prompt || '', false);
      if (!ids.length) ids = [2];
      const out = ids.slice();
      for (let i = 0; i < (maxTokens || 80); i++) {
        const logits = this.model.nextLogits(out.slice(-this.model.config.context));
        let next;
        if (temperature <= 0.01) { next = 0; for (let j = 1; j < logits.length; j++) if (logits[j] > logits[next]) next = j; }
        else {
          let max = -Infinity; for (const x of logits) max = Math.max(max, x / temperature);
          let sum = 0; const probs = new Float32Array(logits.length);
          for (let j = 0; j < logits.length; j++) { probs[j] = Math.exp(logits[j] / temperature - max); sum += probs[j]; }
          let r = Math.random() * sum; next = probs.length - 1;
          for (let j = 0; j < probs.length; j++) { r -= probs[j]; if (r <= 0) { next = j; break; } }
        }
        if (next === 3) break; // <eos>
        out.push(next);
      }
      return this.tokenizer.decode(out);
    }
    checkpoint(name, datasetIds) {
      const opt = { adamT: this.adamT, m: {}, v: {} };
      for (const p of this.model.params) { opt.m[p.name] = Array.from(this.m[p.name]); opt.v[p.name] = Array.from(this.v[p.name]); }
      return {
        id: 'ckpt-' + Date.now(), name: name || 'checkpoint step ' + this.step,
        createdAt: Date.now(), updatedAt: Date.now(),
        step: this.step, epoch: this.epoch, lr: this.lr, history: this.history,
        datasetIds: datasetIds || [], tokenizer: this.tokenizer.toJSON(),
        model: this.model.serialize(), optimizer: opt
      };
    }
    static fromCheckpoint(ckpt) {
      const tokenizer = BPETokenizer.fromJSON(ckpt.tokenizer);
      const model = TransformerLM.deserialize(ckpt.model);
      const t = new Trainer(model, tokenizer, { lr: ckpt.lr });
      t.step = ckpt.step; t.epoch = ckpt.epoch || 0; t.history = ckpt.history || [];
      t.adamT = ckpt.optimizer.adamT;
      for (const p of model.params) { t.m[p.name].set(ckpt.optimizer.m[p.name]); t.v[p.name].set(ckpt.optimizer.v[p.name]); }
      return t;
    }
  }
  global.Trainer004 = Trainer;
  global.detectWebGPU004 = detectWebGPU;
  if (typeof module !== 'undefined' && module.exports) module.exports = { Trainer, detectWebGPU };
})(typeof window !== 'undefined' ? window : globalThis);
