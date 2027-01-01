// checks the webassembly engine against the x86 one (bin\chat).
//   node site\test.mjs [model=models\mnemonic-q8.mnm] [rows=1] [threads=all] [docs=2000] [tol=5e-4]
//     [val=datasets\chat\val2048.tok] [q="Hi! Who are you?"] [max=60] [long="What is a black hole?"]
//     [old=another-engine.wasm] [tok=datasets\tokenizer.bin] [text=datasets\fineweb\shard_01822.docs]
// tok is the model's tokenizer. text is what the wasm tokenizer is checked on: a .docs file
// with the .tok bin\tokenize made from it with that tokenizer next to it
// tol is how far the two losses may be apart. int4 needs more: the engines' int4 math
// lands ~8e-4 apart on the 126M, against ~1e-5 for int8.
// long is a question whose reply the repetition penalty changes. with int8 and int4 weights
// the two engines can go separate ways where the best two tokens are nearly tied (about
// 0.1 at most on the 126M, never with f32), so another model may need a different one here.
// old is a build from before a change that shouldn't have changed what a caller gets who
// doesn't use the new things: it has to give the same logits and picks, bit for bit
// the wasm runs exactly as on the page: one driver, helpers in worker threads,
// one shared memory
import { readFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { Worker, isMainThread, workerData } from 'node:worker_threads'
import { availableParallelism } from 'node:os'
import { fileURLToPath } from 'node:url'

if (!isMainThread) {
  const { module, mem, id } = workerData
  new WebAssembly.Instance(module, { env: { mem } }).exports.helper(id)
}

const arg = (k, d) => (process.argv.find(a => a.startsWith(k + '=')) || '').slice(k.length + 1) || d
const root = fileURLToPath(new URL('..', import.meta.url))
const path = p => root + p
let bad = 0
const check = (ok, what) => { console.log((ok ? '  ok    ' : '  FAIL  ') + what); if (!ok) bad++ }

const module = new WebAssembly.Module(readFileSync(path('site/engine.wasm')))
const mem = new WebAssembly.Memory({ initial: 64, maximum: 65536, shared: true })
const e = new WebAssembly.Instance(module, { env: { mem } }).exports
const put = bytes => { const p = e.alloc(bytes.length); new Uint8Array(mem.buffer, p, bytes.length).set(bytes); return p }

// math: wasm has no transcendental instructions, these are ours
{
  let worst = 0
  const rel = (a, b) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-300)
  for (let x = -30; x <= 5; x += 0.01) worst = Math.max(worst, rel(e.t_exp(x), Math.exp(x)))
  for (let x = 1e-6; x < 1e6; x *= 1.01) worst = Math.max(worst, rel(e.t_log(x), Math.log(x)))
  let wsc = 0
  for (let x = 0; x < 2100; x += 0.37) wsc = Math.max(wsc, Math.abs(e.t_sin(x) - Math.sin(x)), Math.abs(e.t_cos(x) - Math.cos(x)))
  check(worst < 1e-14, `exp and log vs Math, worst relative error ${worst.toExponential(2)}`)
  check(wsc < 1e-12, `sin and cos on [0, 2100) vs Math, worst error ${wsc.toExponential(2)}`)
}

// tokenizer: the validation docs must encode to exactly what bin\tokenize wrote
const tokname = arg('tok', 'datasets\\tokenizer.bin')
const tokfile = readFileSync(path(tokname.replace(/\\/g, '/')))
check(e.tok_load(put(tokfile), tokfile.length) === 1, 'tokenizer loads')
const io = e.alloc(16 << 20)           // text in (up to 8 MB), tokens out after it
const encode = s => {
  const b = typeof s === 'string' ? new TextEncoder().encode(s) : s
  new Uint8Array(mem.buffer, io, b.length).set(b)
  const n = e.tok_encode(io, b.length, io + (8 << 20))
  return new Uint16Array(mem.buffer.slice(io + (8 << 20), io + (8 << 20) + 2 * n))
}
const bytes = t => new Uint8Array(mem.buffer, e.tok_bytes(t), e.tok_len(t))
{
  const text_ = arg('text', 'datasets\\fineweb\\shard_01822.docs').replace(/\\/g, '/')
  const docs = readFileSync(path(text_))
  const toks = readFileSync(path(text_.replace(/\.docs$/, '.tok')))
  check(toks.readBigUInt64LE(32) === tokfile.readBigUInt64LE(24), `${text_} was tokenized with ${tokname}`)
  const dv = new DataView(docs.buffer, docs.byteOffset)
  const tv = new Uint16Array(toks.buffer, toks.byteOffset + 64, (toks.length - 64) >> 1)
  const ndocs = Number(dv.getBigUint64(8, true)), offs = Number(dv.getBigUint64(32, true)), text = Number(dv.getBigUint64(56, true))
  const want = Math.min(ndocs, +arg('docs', 2000))
  let pos = 0, n = 0, bytesIn = 0, first = -1
  const t0 = performance.now()
  for (let i = 0; i < want && first < 0; i++) {
    const a = text + Number(dv.getBigUint64(offs + 8 * i, true)), b = text + Number(dv.getBigUint64(offs + 8 * i + 8, true))
    const got = encode(docs.subarray(a, b))
    if (tv[pos] !== 32752) first = i
    pos++
    for (let k = 0; k < got.length; k++) if (got[k] !== tv[pos + k]) { first = i; break }
    pos += got.length; n += got.length; bytesIn += b - a
  }
  // a doc that came out short only shows at the next <|bos|>, which the last one doesn't have
  if (first < 0 && tv[pos] !== 32752 && pos !== tv.length) first = want - 1
  const secs = (performance.now() - t0) / 1000
  check(first < 0, `${want} validation docs (${(bytesIn / 1e6).toFixed(1)} MB) encode to the same ${n} tokens as bin\\tokenize` +
    (first >= 0 ? `, first mismatch in doc ${first}` : `, ${(bytesIn / 1e6 / secs).toFixed(1)} MB/s`))
  let round = true
  for (const s of ["Hello, world! It's 2026... ", "  spaces\n\n\ttabs\r\n", "naïve café — “quotes” 😀 日本語。", "x=123456; y'll we've I'M"]) {
    const t = encode(s), back = new Uint8Array(t.reduce((n, k) => n + e.tok_len(k), 0))
    let o = 0
    for (const k of t) { back.set(bytes(k), o); o += e.tok_len(k) }
    round &&= new TextDecoder().decode(back) === s
  }
  check(round, 'decode(encode(s)) == s on unicode, digits, contractions, whitespace')
  check(new TextDecoder().decode(bytes(32756)) === '<|end|>' && new TextDecoder().decode(bytes(32760)) === '<|reserved|>', 'special token names')
}

// the model
const model = arg('model', 'models\\mnemonic-q8.mnm')
{
  const f = readFileSync(path(model))
  const r = e.eng_load(put(f), f.length)
  check(r === 1, `${model} loads (${(f.length / 1048576).toFixed(0)} MB, ${e.eng_get(0)} layers, d ${e.eng_get(1)}, ctx ${e.eng_get(7)})`)
  if (r !== 1) process.exit(1)
}

// a stuck job blocks this thread inside the wasm for good, where no timer can run,
// so a watchdog thread fails the test instead of letting test.bat hang
new Worker(`
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 600000)
  require('node:fs').writeSync(1, '  FAIL  stuck for 10 minutes, a job never finished\\n')
  process.kill(process.pid)
`, { eval: true }).unref()

// helpers. their ids start at 1, as if the page's helper 0 never started: the engine
// has to count only the helpers that are really there
const want = +arg('threads', availableParallelism())
const workers = []
for (let i = 0; i < want - 1; i++) workers.push(new Worker(new URL(import.meta.url), { workerData: { module, mem, id: i + 1 } }))
const ready = new Int32Array(mem.buffer, 320, 1)
while (Atomics.load(ready, 0) < want - 1) await new Promise(r => setTimeout(r, 5))
const threads = e.set_threads(want)
const native = [`model=${model}`, `tok=${tokname}`, ...(arg('threads') ? [`threads=${want}`] : [])]   // for bin\chat

// loss on the first rows of the chat val file, next to bin\chat's on the same rows.
// the file packed for this model's context: bin\chat refuses any other
{
  const rows = +arg('rows', 1)
  const T = e.eng_get(7)
  const vname = arg('val', `datasets\\chat\\${T === 1024 ? 'val.tok' : `val${T}.tok`}`)
  const vf = readFileSync(path(vname.replace(/\\/g, '/')))
  const tv = new Uint16Array(vf.buffer, vf.byteOffset + 64, (vf.length - 64) >> 1)
  const chat = vf.readBigUInt64LE(40) & 1n    // a plain file: every token is a target
  let sum = 0, cnt = 0
  const t0 = performance.now()
  for (let r = 0; r < rows; r++) {
    e.eng_reset()
    for (let t = 0; t < T; t++) {
      e.eng_step(tv[r * T + t] & 0x7fff, 1)
      const tgt = tv[r * T + t + 1]
      if (!chat || tgt & 0x8000) { sum += e.eng_nll(tgt & 0x7fff); cnt++ }
    }
  }
  const secs = (performance.now() - t0) / 1000
  const out = execFileSync(path('bin/chat.exe'), [...native, `eval=${vname}`, `rows=${rows}`], { cwd: root }).toString()
  const m = out.match(/loss ([\d.]+) over (\d+) targets, ([\d.]+) tok\/s/)
  const loss = sum / cnt
  check(m && +m[2] === cnt && Math.abs(loss - +m[1]) < +arg('tol', 5e-4),
    `loss ${loss.toFixed(5)} over ${cnt} targets, bin\\chat says ${m ? m[1] : '?'} (${rows} row${rows > 1 ? 's' : ''})`)
  console.log(`        wasm ${(rows * T / secs).toFixed(1)} tok/s on ${threads} threads, bin\\chat ${m ? m[3] : '?'} tok/s`)
}

// the repetition penalty by itself, on the logits the last step left: a token counts once
// however often it's in the list, and nothing else moves by a bit
const recent = e.alloc(2048)
const list = toks => { new Uint16Array(mem.buffer, recent, 1024).set(toks); return toks.length }
const logits = new Float32Array(mem.buffer, e.eng_get(24), e.eng_get(6))
const bits = l => new Uint32Array(l.slice().buffer)
const same = (a, b) => { const x = bits(a), y = bits(b); return x.length === y.length && x.every((v, i) => v === y[i]) }
const penalized = (was, toks, rep) => {
  const r = Math.fround(rep), l = was.slice()
  for (const t of new Set(toks)) if (t < 32752) l[t] = was[t] > 0 ? was[t] / r : was[t] * r
  return l
}
{
  const was = logits.slice()
  let hi = 0, lo = 0
  was.forEach((x, i) => { if (x > was[hi]) hi = i; if (x < was[lo]) lo = i })
  const toks = [hi, 1000, lo, hi, 2000, 1000, lo, hi, 32756, 32753]
  let off = true
  for (const rep of [1, 0, -1.05, NaN, undefined]) { e.samp_penalize(recent, list(toks), rep); off &&= same(logits, was) }
  e.samp_penalize(recent, 0, 1.05)
  check(off && same(logits, was), 'rep 1, 0, negative, nan or left out, and an empty list, leave the logits alone')
  e.samp_penalize(recent, list(toks), 1.05)
  check(was[hi] > 0 && was[lo] < 0 && !same(logits, was) && same(logits, penalized(was, toks, 1.05)) && logits[32756] === was[32756],
    'rep 1.05 divides the positive logits and multiplies the negative ones, once each, <|end|> not at all')
}

// greedy replies, same as bin\chat temp=0. rep goes over the reply's last win tokens (always
// 64 in bin\chat), and without one the sampler gets the logits as they are, like before
// there was a penalty
let slips = 0, passes = 0
const greedy = (q, max, rep, win = 64) => {
  e.eng_reset()
  const prompt = [32752, 32753, ...encode(q), 32756, 32754]
  prompt.forEach((t, i) => e.eng_step(t, i === prompt.length - 1 ? 1 : 0))
  const toks = []
  while (toks.length < max) {
    if (rep) {
      const was = logits.slice(), last = toks.slice(-win)
      e.samp_penalize(recent, list(last), rep)
      passes++
      if (!same(logits, penalized(was, last, rep))) slips++
    }
    const t = e.samp_pick(0, 0.9, 0.5)
    if (t >= 32752) break
    toks.push(t)
    e.eng_step(t, 1)
  }
  return toks
}
const said = (q, max, rep) => {
  const out = execFileSync(path('bin/chat.exe'), [...native, 'temp=0', `rep=${rep}`, `max=${max}`], { cwd: root, input: q + '\n' }).toString()
  const m = out.match(/\x1b\[0m {2}(.*?)\r\n\x1b\[90m {2}\[(\d+) tokens/s)
  return m ? { text: m[1].replace(/\r\n/g, '\n'), n: +m[2] } : { text: '', n: -1 }
}
{
  const long = arg('long', 'What is a black hole?')
  for (const [q, max, rep] of [[arg('q', 'Hi! Who are you?'), +arg('max', 60), 1], [arg('q', 'Hi! Who are you?'), +arg('max', 60), 1.05], [long, 160, 1.05]]) {
    const toks = greedy(q, max, rep), text = new TextDecoder().decode(new Uint8Array(toks.flatMap(t => [...bytes(t)])))
    const x86 = said(q, max, rep), ok = x86.text === text + (toks.length === max ? ' ...' : '') && x86.n === toks.length
    const show = t => JSON.stringify(t.length > 100 ? t.slice(0, 100) + '...' : t)
    check(ok, `greedy, rep ${rep}: "${q}" -> ${show(text)}, ${toks.length} tokens` + (ok ? '' : `, bin\\chat: ${show(x86.text)}, ${x86.n}`))
  }
  const none = greedy(long, 160), one = greedy(long, 160, 1), pen = greedy(long, 160, 1.05)
  check(none.join() === one.join(), `rep 1 picks the same ${one.length} tokens as no penalty at all`)
  check(none.join() !== pen.join(), 'and rep 1.05 picks others on that question')
  const wide = greedy(long, 300, 1.1, 512)
  check(slips === 0 && wide.join() !== greedy(long, 300, 1.1).join(), `the logits of ${passes} penalties, 1.1 over 512 tokens too, are the plain js version's to the bit`)
}

// an older build next to this one, on the same prompts and the same random numbers
if (arg('old')) {
  const mem2 = new WebAssembly.Memory({ initial: 64, maximum: 65536, shared: true })
  const o = new WebAssembly.Instance(new WebAssembly.Module(readFileSync(arg('old'))), { env: { mem: mem2 } }).exports
  const load = name => { const f = readFileSync(path(name)), p = o.alloc(f.length); new Uint8Array(mem2.buffer, p, f.length).set(f); return [p, f.length] }
  o.tok_load(...load(tokname.replace(/\\/g, '/')))
  o.eng_load(...load(model))
  const theirs = new Float32Array(mem2.buffer, o.eng_get(24), o.eng_get(6))
  let picks = 0, off = 0
  const qs = ['Tell me a story about a dog.', 'What is a black hole?', 'Explain how a car engine works.']
  for (const temp of [0, 0.7]) for (const [k, q] of qs.entries()) {
    const prompt = [32752, 32753, ...encode(q), 32756, 32754]
    for (const x of [o, e]) { x.eng_reset(); prompt.forEach((t, i) => x.eng_step(t, i === prompt.length - 1 ? 1 : 0)) }
    for (let i = 0, seed = 12345 + k; i < 200; i++) {
      seed = (seed * 1103515245 + 12345) & 0x7fffffff
      const l = same(logits, theirs), a = o.samp_pick(temp, 0.9, seed / 2 ** 31), b = e.samp_pick(temp, 0.9, seed / 2 ** 31)
      picks++
      if (!l || a !== b) off++
      if (a >= 32752) break
      o.eng_step(a, 1)
      e.eng_step(a, 1)
    }
  }
  const gone = Object.keys(o).filter(k => !(k in e)), fresh = Object.keys(e).filter(k => !(k in o))
  check(!off && !gone.length, `${picks} picks at temp 0 and 0.7: same logits and tokens as ${arg('old')}` + (off ? `, but not ${off}` : '') +
    (gone.length ? `, exports gone: ${gone}` : '') + `, new exports: ${fresh.join(', ') || 'none'}`)
}

// two tables (header 96 = where U starts): the same model with its output table's rows
// moved up by one has to give the same logits moved up by one, to the bit. a lookup from
// U or a logit from E would both show. (last: it loads over the model)
{
  const V = e.eng_get(6), D = e.eng_get(1), qt = e.eng_get(11)
  const a64 = n => Math.ceil(n / 64) * 64
  const rowb = [4 * D, D, D / 2][qt], sclb = [0, 4, D / 8][qt], size = a64(V * rowb) + a64(V * sclb)
  const file = readFileSync(path(model)), u = Number(file.readBigUInt64LE(96))
  const out = u || 4096, rest = out + size             // the table the logits come from, what's after it
  const two = Buffer.concat([file.subarray(0, u || rest), file.subarray(out, rest), file.subarray(rest)])
  two.writeBigUInt64LE(BigInt(u || rest), 96)
  two.write('MNMODEL2', 0)
  const at = u || rest
  for (const [o, w, n] of [[0, rowb, V * rowb], [a64(V * rowb), sclb, V * sclb]]) {
    const t = file.subarray(out + o, out + o + n)
    two.set(t.subarray(w), at + o)
    two.set(t.subarray(0, w), at + o + n - w)
  }
  const prompt = [32752, 32753, ...encode('Why is the sky blue?'), 32756, 32754]
  const run = () => {
    e.eng_reset()
    return prompt.map(t => { e.eng_step(t, 1); return new Uint32Array(mem.buffer, e.eng_get(24), V).slice() })
  }
  const was = run()
  // one copy in wasm memory, its header rewritten in place: nothing is ever freed
  // there, and a big model wouldn't fit in 4 GB four times
  const p = put(two)
  const load = (magic, at) => {
    const head = new DataView(mem.buffer, p, 4096)
    new Uint8Array(mem.buffer, p, 8).set(Buffer.from(magic))
    head.setBigUint64(96, BigInt(at), true)
    return e.eng_load(p, two.length)
  }
  check(load('MNMODEL2', (u || rest) + 64) === 0, "a second table that isn't right behind the first is refused")
  check(load('MNMODEL1', u || rest) === 0, 'a second table under the one-table magic is refused')
  check(load('MNMODEL2', 0) === 0, 'the two-table magic without a second table is refused')
  const r = load('MNMODEL2', u || rest)
  const off = r === 1 ? run().reduce((n, l, p) => n + l.reduce((n, x, i) => n + (x !== was[p][(i + 1) % V]), 0), 0) : -1
  check(off === 0, `two tables, ${['f32', 'int8', 'int4'][qt]}: looked up in the first, logits from the second, ${prompt.length} positions on ${threads} threads` + (off ? `, ${off} logits differ` : ''))
}

console.log(bad ? '  SOME CHECKS FAILED' : '  all passed')
process.exit(bad ? 1 : 0)
