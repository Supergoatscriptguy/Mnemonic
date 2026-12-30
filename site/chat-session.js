// what a chat page needs around engine.wasm, and nothing about how the page looks.
//   open()    the page's side: starts the workers, gets the model, then send / stop / reset
//   serve()   what those workers run (chat-worker.js). one drives, the rest help
//   Session   the conversation itself. it blocks while it works, so it lives in a worker
// the rules (template, trimming, what a stopped reply leaves behind) are chat\chat.asm's.
// only the cap on a long message differs: half the context here, more there. both drop
// its middle and keep the start and the end

const BOS = 32752, USER = 32753, ASSIST = 32754, END = 32756, SPECIAL0 = 32752
const RESERVE = 512        // room kept for a reply. 95% of the training ones are shorter
const TEXT = 1 << 18       // bytes of text the tokenizer gets at once
const CACHE = 'mnemonic-models'

// rep looks at the reply's last `window` tokens, never at <|end|>. rep 1 or window 0 is off
export const defaults = { temp: 0.7, topp: 0.9, rep: 1.05, window: 64, max: 700 }

// ---- the conversation

export class Session {
  // e = the exports of an engine with a tokenizer and a model loaded, mem = its memory
  constructor(e, mem) {
    this.e = e
    this.mem = mem
    this.ctx = e.eng_get(7)
    this.io = e.alloc(3 * TEXT)              // text, then its tokens
    this.out = e.alloc(2 * this.ctx)         // the reply so far, for the penalty
    this.reset()
  }

  // hist is the conversation's tokens by position. the kv cache can be behind it
  // (after a trim, or a stop during the reading), send() catches up
  reset() {
    this.hist = [BOS]
    this.e.eng_reset()
  }

  get pos() { return this.e.eng_get(12) }
  get exchanges() { return this.hist.filter(t => t === USER).length }

  // on: reading(done, total), token(text, n, secs), cut({ from, to }), trimmed({ dropped, kept }),
  // all optional. stopped() is asked before every token, read or written
  send(text, opts = {}, on = {}, stopped = () => false) {
    const e = this.e, T = this.ctx, s = {}
    for (const k in defaults) s[k] = opts[k] ?? defaults[k]

    const { toks, cut } = this.fit(text)
    if (cut) on.cut?.(cut)
    const turn = [USER, ...toks, END, ASSIST]
    // room for it and a reply? if not, the oldest exchanges go. a small context can't spare 512
    const need = turn.length + Math.min(s.max, RESERVE, T >> 2) + 1
    if (this.hist.length > 1 && this.hist.length + need > T) {
      const had = this.exchanges
      this.trim(need)
      on.trimmed?.({ dropped: had - this.exchanges, kept: this.exchanges })
    }

    const start = this.hist.length, from = this.pos
    this.hist.push(...turn)
    const read = this.hist.length - from
    let t0 = performance.now()
    for (;;) {
      // asked after the last one too, a stop that came during it still counts
      if (stopped()) {
        // the message is taken back, the cache past it just gets written over
        const done = this.pos - from
        this.hist.length = start
        e.eng_rewind(start)
        return this.result('unread', 0, 0, done, performance.now() - t0)
      }
      if (this.pos >= this.hist.length) break
      e.eng_step(this.hist[this.pos], this.pos + 1 === this.hist.length ? 1 : 0)
      on.reading?.(this.pos - from, read)
    }
    const readms = performance.now() - t0

    const out = new Uint16Array(this.mem.buffer, this.out, T)
    const dec = new TextDecoder('utf-8', { ignoreBOM: true })
    let n = 0, end = 'done'
    t0 = performance.now()
    while (end === 'done') {
      const w = Math.max(0, Math.min(n, s.window) | 0)
      e.samp_penalize(this.out + 2 * (n - w), w, s.rep)
      const t = e.samp_pick(s.temp, s.topp, Math.random())
      if (t >= SPECIAL0) break               // <|end|>, or any other special
      out[n++] = t
      on.token?.(dec.decode(this.bytes(t), { stream: true }), n, (performance.now() - t0) / 1000)
      if (n >= s.max) end = 'max'
      else if (this.pos + 3 > T) end = 'context'   // only room left for this one and <|end|>
      else if (stopped()) end = 'stopped'
      // it's on the page, so it goes in the history even if it's the last one
      if (end === 'done' || this.pos + 2 <= T) this.step(t, end === 'done' ? 1 : 0)
    }
    const rest = dec.decode()                // half a character, if it was cut off there
    if (rest) on.token?.(rest, n, (performance.now() - t0) / 1000)
    if (this.pos < T) this.step(END, 0)      // the turn ends with <|end|> either way
    return this.result(end, n, performance.now() - t0, read, readms)
  }

  result(end, tokens, ms, read, readms) {
    return { end, tokens, secs: ms / 1000, rate: tokens ? tokens / ms * 1000 : 0, read, readSecs: readms / 1000,
      used: this.hist.length, ctx: this.ctx, exchanges: this.exchanges }
  }

  step(t, want) {
    this.hist.push(t)
    this.e.eng_step(t, want)
  }

  bytes(t) {
    return new Uint8Array(this.mem.buffer, this.e.tok_bytes(t), this.e.tok_len(t)).slice()
  }

  encode(b) {
    new Uint8Array(this.mem.buffer, this.io, b.length).set(b)
    const n = this.e.tok_encode(this.io, b.length, this.io + TEXT)
    return Array.from(new Uint16Array(this.mem.buffer, this.io + TEXT, n))
  }

  // the message as tokens, at most half the context. a longer one keeps its start and its
  // end, where the question usually is, and cut says what's gone: text.slice(from, to)
  fit(text) {
    const room = (this.ctx >> 1) - 1
    const b = new TextEncoder().encode(text)
    const all = b.length <= TEXT && this.encode(b)
    if (all && all.length <= room) return { toks: all }
    const gap = this.encode(new TextEncoder().encode('\n...\n'))
    const half = (room - gap.length) >> 1
    let head = all || this.encode(b.subarray(0, TEXT)), tail = all || this.encode(b.subarray(-TEXT))
    head = head.slice(0, this.edge(head, half, -1))
    tail = tail.slice(this.edge(tail, tail.length - half, 1))
    const size = toks => toks.reduce((n, t) => n + this.e.tok_len(t), 0)
    const chars = b => new TextDecoder('utf-8', { ignoreBOM: true }).decode(b).length
    const from = chars(b.subarray(0, size(head))), to = text.length - chars(b.subarray(b.length - size(tail)))
    return { toks: [...head, ...gap, ...tail], cut: { from, to } }
  }

  // a good place to cut near token k, going one way: where a word starts, or if there's
  // none close by (chinese, a long url) at least not inside a character
  edge(toks, k, by) {
    const first = i => new Uint8Array(this.mem.buffer, this.e.tok_bytes(toks[i]), 1)[0]
    const inside = i => i > 0 && i < toks.length
    for (let i = k; inside(i) && Math.abs(i - k) < 32; i += by) if (first(i) === 32 || first(i) === 10) return i
    while (inside(k) && (first(k) & 0xc0) === 0x80) k += by
    return k
  }

  // need = how many tokens still have to fit. drops whole exchanges (each starts at its
  // <|user|>) from the front. what stays is at most half the context, so this isn't needed
  // again on the very next message. the last exchange stays even if it's bigger, as long
  // as there's room. same as trim in chat.asm
  trim(need) {
    const h = this.hist, end = h.length, room = this.ctx - need - 1, aim = Math.min(this.ctx >> 1, room)
    let i = 1, last = 1
    for (; i < end; i++) {
      if (h[i] !== USER) continue
      last = i
      if (end - i <= aim) break
    }
    if (i === end && end - last <= room) i = last
    this.reset()
    this.hist.push(...h.slice(i))
  }
}

// ---- the workers

// port = self in a browser's worker, parentPort in node's
export function serve(port) {
  let e, session, stop
  const jobs = {
    help: m => new WebAssembly.Instance(m.module, { env: { mem: m.mem } }).exports.helper(m.n),   // never comes back
    load: async (m, tell) => {
      stop = m.stop
      e = new WebAssembly.Instance(m.module, { env: { mem: m.mem } }).exports
      session = await load(e, m, tell).catch(err => {   // the engine traps when the memory won't grow
        throw err instanceof WebAssembly.RuntimeError ? oops('memory', "couldn't get enough memory for the model") : err
      })
      const get = e.eng_get
      return { threads: e.set_threads(m.threads), memory: m.mem.buffer.byteLength,
        info: { layers: get(0), d: get(1), heads: get(2), kvheads: get(3), ffn: get(5), vocab: get(6), ctx: get(7), quant: ['f32', 'int8', 'int4'][get(11)] } }
    },
    send: (m, tell) => {
      let last = 0
      const reading = (done, total) => {     // not for every token
        const now = performance.now()
        if (done === total || now - last > 100) { tell('reading', done, total); last = now }
      }
      const on = { reading, token: (...a) => tell('token', ...a), cut: c => tell('cut', c), trimmed: t => tell('trimmed', t) }
      return session.send(m.text, m.opts, on, () => Atomics.load(stop, 0) >= m.id)
    },
    reset: () => session.reset(),
    threads: m => e.set_threads(m.threads),
  }
  port.onmessage = async ({ data: m }) => {
    try {
      const result = await jobs[m.job](m, (event, ...args) => port.postMessage({ id: m.id, event, args }))
      port.postMessage({ id: m.id, result })
    } catch (err) {
      port.postMessage({ id: m.id, error: String(err?.message || err), code: err?.code || 'engine' })
    }
  }
}

const oops = (code, msg) => Object.assign(new Error(msg), { code })

async function load(e, m, tell) {
  const lost = () => { throw oops('download', "couldn't download the tokenizer") }
  const res = await fetch(m.tokenizer).catch(lost)
  if (!res.ok) throw oops('download', `couldn't download the tokenizer (${res.status})`)
  const tok = new Uint8Array(await res.arrayBuffer().catch(lost))
  const p = e.alloc(tok.length)
  new Uint8Array(m.mem.buffer, p, tok.length).set(tok)
  if (e.tok_load(p, tok.length) !== 1) throw oops('model', "that isn't a tokenizer")
  const q = e.alloc(m.model.bytes)
  const copy = await download(m.model, new Uint8Array(m.mem.buffer, q, m.model.bytes), tell)
  let r
  try { r = e.eng_load(q, m.model.bytes) }
  catch (err) {                        // out of memory, likely. an old copy has loaded before, leave it
    if (!copy.cached) await copy.drop()
    throw err
  }
  if (r !== 1) {
    await copy.drop()
    throw oops('model', r === 2 ? 'the model was made with a different tokenizer' : "that isn't a model file")
  }
  const session = new Session(e, m.mem)
  // the helpers count themselves in; don't wait forever on one that never started
  const ready = new Int32Array(m.mem.buffer, 320, 1)
  for (let i = 0; i < 100 && Atomics.load(ready, 0) < m.helpers; i++) await new Promise(r => setTimeout(r, 20))
  return session
}

// streams the model into wasm memory. the first time keeps a copy in the browser's cache,
// drop() throws it out again if the file turns out to be no good
async function download({ url, bytes }, view, tell) {
  let cache = null, res = null
  try {
    cache = await caches.open(CACHE)
    res = await cache.match(url)
    if (res && +res.headers.get('content-length') !== bytes) { await cache.delete(url); res = null }
  } catch { res = null }
  const cached = !!res
  let saved = null
  // the copy needs this thread's event loop, which a reply blocks, and is lost if the chat
  // is closed before it's done. it's a second or so behind, so wait for it (not forever)
  const written = () => saved && Promise.race([saved, new Promise(r => setTimeout(r, 20000))])
  const drop = async () => {
    await written()
    await cache?.delete(url).catch(() => {})
  }
  if (!res) {
    try { res = await fetch(url) } catch { throw oops('download', "couldn't download the model") }
    if (!res.ok) throw oops('download', `couldn't download the model (${res.status})`)
    if (cache) saved = cache.put(url, res.clone()).catch(() => {})   // (a full disk just means no copy)
  }
  try {
    const reader = res.body.getReader()
    let got = 0, last = 0
    for (;;) {
      const { done, value } = await reader.read().catch(() => { throw oops('download', 'the download broke off') })
      if (done) break
      if (got + value.length > bytes) throw oops('download', `the model file is bigger than the ${bytes} bytes it should be`)
      view.set(value, got)
      got += value.length
      const now = performance.now()
      if (now - last > 100) { tell('progress', got, bytes, cached); last = now }
    }
    if (got !== bytes) throw oops('download', 'the download stopped early')
    tell('progress', got, bytes, cached)
  } catch (err) {
    await drop()
    throw err
  }
  await written()
  return { cached, drop }
}

// ---- the page

export const cores = () => globalThis.navigator?.hardwareConcurrency || 4

// what bin\chat takes: a token reads every weight once, so more threads soon only get in
// each other's way
export const goodThreads = () => Math.max(1, Math.min(12, Math.floor(cores() * 3 / 4)))

// starts everything and resolves when the model is ready to talk. what it needs:
//   worker      a function that makes a new worker running chat-worker.js
//   engine, tokenizer   the urls of engine.wasm and tokenizer.bin
//   model       { url, bytes }
// and optional: threads, progress(got, total, cached), signal (an AbortSignal, cancels)
export async function open({ worker, engine, tokenizer, model, threads = goodThreads(), progress, signal }) {
  if (typeof SharedArrayBuffer === 'undefined' || globalThis.crossOriginIsolated === false)
    throw oops('isolation', "the page isn't cross-origin isolated, so it can't share memory with its threads")
  const res = await fetch(engine, { signal }).catch(() => { throw oops(signal?.aborted ? 'closed' : 'download', "couldn't download the engine") })
  if (!res.ok) throw oops('download', `couldn't download the engine (${res.status})`)
  const file = await res.arrayBuffer().catch(() => { throw oops(signal?.aborted ? 'closed' : 'download', "couldn't download the engine") })
  const module = await WebAssembly.compile(file).catch(() => { throw oops('simd', "this browser can't run the engine, it needs webassembly simd and threads") })
  // the model, its kv cache and buffers all live in one shared memory
  const pages = Math.min(65536, Math.ceil((model.bytes * 1.3 + (256 << 20)) / 65536))
  let mem
  try { mem = new WebAssembly.Memory({ initial: 256, maximum: pages, shared: true }) }
  catch { throw oops('memory', "couldn't get enough memory for the model") }

  const flag = new Int32Array(new SharedArrayBuffer(4))   // sends up to this id should stop
  const calls = new Map()
  let last = 0, sending = 0, dead = null
  const helpers = Array.from({ length: Math.max(cores(), threads) - 1 }, worker)
  const driver = worker()

  function close(err = oops('closed', 'the chat was closed')) {
    if (dead) return
    dead = err
    driver.terminate()
    helpers.forEach(w => w.terminate())
    helpers.length = 0
    calls.forEach(c => c.reject(err))
    calls.clear()
  }
  const call = (job, m, on = {}) => new Promise((resolve, reject) => {
    if (dead) return reject(dead)
    calls.set(++last, { resolve, reject, on })
    driver.postMessage({ ...m, job, id: last })
  })
  driver.onmessage = ({ data: m }) => {
    const c = calls.get(m.id)
    if (!c) return
    if (m.event) return c.on[m.event]?.(...m.args)
    // after an error there's no telling what state the engine is in
    if (m.error) return close(oops(m.code, m.error))
    calls.delete(m.id)
    c.resolve(m.result)
  }
  driver.onerror = ev => close(oops('engine', ev.message || "the engine's worker didn't start"))
  if (signal?.aborted) close()
  signal?.addEventListener('abort', () => close(), { once: true })

  if (!dead) helpers.forEach((w, n) => w.postMessage({ job: 'help', module, mem, n }))
  const { info, ...got } = await call('load', { module, mem, stop: flag, tokenizer, model, helpers: helpers.length, threads }, { progress })

  const chat = {
    info,                      // layers, d, heads, kvheads, ffn, vocab, ctx, quant
    threads: got.threads,      // how many it really runs on
    memory: got.memory,        // bytes
    get busy() { return sending !== 0 },
    // resolves when the reply is over, however it ended
    async send(text, opts, on) {
      if (dead) throw dead            // sending is only cleared a moment after close()
      if (sending) throw oops('busy', 'still busy with the last message')
      const p = call('send', { text, opts }, on)
      sending = last
      try { return await p } finally { sending = 0 }
    },
    stop() { if (sending) Atomics.store(flag, 0, sending) },
    // a new conversation. a reply that's still going stops first
    reset() { chat.stop(); return call('reset') },
    // takes effect after the reply that's going on
    async setThreads(n) { return chat.threads = await call('threads', { threads: n }) },
    close: () => close(),
  }
  return chat
}

// ---- the browser's copies of the models

// is there a whole copy? ask again after a load: a browser may refuse to keep one
export async function isCached({ url, bytes }) {
  try {
    const r = await (await caches.open(CACHE)).match(url)
    return !!r && +r.headers.get('content-length') === bytes
  } catch { return false }
}

export async function forget({ url }) {
  try { await (await caches.open(CACHE)).delete(url) } catch {}
}

// drops every copy that isn't one of these models. (a new version needs a new url)
export async function prune(models) {
  try {
    const cache = await caches.open(CACHE)
    for (const r of await cache.keys()) if (!models.some(m => m.url === r.url)) await cache.delete(r)
  } catch {}
}
