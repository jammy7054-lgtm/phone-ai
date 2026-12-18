// Language Foundation 004 — IndexedDB storage.
// Datasets, tokenizer and checkpoints live in SEPARATE object stores.
(function (global) {
  'use strict';
  const DB_NAME = 'language-foundation-004';
  const STORES = ['datasets', 'tokenizer', 'checkpoints', 'meta'];

  function openDB() {
    return new Promise((resolve, reject) => {
      if (typeof indexedDB === 'undefined') { reject(new Error('IndexedDB is not available in this browser.')); return; }
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        for (const s of STORES) if (!db.objectStoreNames.contains(s)) db.createObjectStore(s, { keyPath: 'id' });
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }
  async function tx(store, mode, fn) {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const t = db.transaction(store, mode);
      const req = fn(t.objectStore(store));
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
      t.oncomplete = () => db.close();
    });
  }
  const Storage004 = {
    put: (store, record) => tx(store, 'readwrite', s => s.put(record)),
    get: (store, id) => tx(store, 'readonly', s => s.get(id)),
    getAll: (store) => tx(store, 'readonly', s => s.getAll()),
    remove: (store, id) => tx(store, 'readwrite', s => s.delete(id)),
    async latest(store) {
      const all = await Storage004.getAll(store);
      return all.sort((a, b) => (b.updatedAt || b.createdAt || 0) - (a.updatedAt || a.createdAt || 0))[0] || null;
    }
  };

  // ---- text utilities: cleaning, dedup, hashing, splitting ----
  function cleanText(text, options) {
    const o = Object.assign({ normalizeWhitespace: true, trimLines: true, removeDuplicateLines: true, removeEmptyLines: true }, options || {});
    let t = String(text).replace(/\r\n?/g, '\n').replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F]/g, '');
    let lines = t.split('\n');
    if (o.trimLines) lines = lines.map(l => l.trim());
    if (o.normalizeWhitespace) lines = lines.map(l => l.replace(/[ \t]+/g, ' '));
    if (o.removeEmptyLines) lines = lines.filter(l => l.length > 0);
    if (o.removeDuplicateLines) {
      const seen = new Set(); lines = lines.filter(l => { if (seen.has(l)) return false; seen.add(l); return true; });
    }
    return lines.join('\n') + (lines.length ? '\n' : '');
  }
  async function hashText(text) {
    if (global.crypto && crypto.subtle && typeof TextEncoder !== 'undefined') {
      const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
      return Array.from(new Uint8Array(buf)).map(b => b.toString(16).padStart(2, '0')).join('');
    }
    let h = 0x811c9dc5;
    for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 0x01000193); }
    return 'fnv-' + (h >>> 0).toString(16);
  }
  // Deterministic train/validation split by lines (seeded shuffle).
  function splitText(text, validationRatio, seed) {
    const lines = text.split('\n').filter(l => l.length > 0);
    let s = (seed || 42) >>> 0;
    const rand = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
    const idx = lines.map((_, i) => i);
    for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    const nVal = Math.max(1, Math.round(lines.length * (validationRatio == null ? 0.1 : validationRatio)));
    const valSet = new Set(idx.slice(0, nVal));
    const train = [], val = [];
    lines.forEach((l, i) => (valSet.has(i) ? val : train).push(l));
    return { trainText: train.join('\n') + '\n', validationText: val.join('\n') + '\n', trainLines: train.length, validationLines: val.length };
  }
  function textStats(text) {
    return {
      characters: text.length,
      words: (text.match(/\S+/g) || []).length,
      lines: text.split('\n').filter(l => l.length > 0).length
    };
  }

  global.Storage004 = Storage004;
  global.Text004 = { cleanText, hashText, splitText, textStats };
  if (typeof module !== 'undefined' && module.exports) module.exports = { Storage004, cleanText, splitText, textStats };
})(typeof window !== 'undefined' ? window : globalThis);
