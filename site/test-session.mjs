// checks chat-session.js: a long scripted conversation next to the same one in bin\chat,
// messages that are too long, stops at every point, then the whole thing as a page uses
// it, with real workers and downloads.
//   node site\test-session.mjs [model=models\mnemonic-q8.mnm] [threads=6] [max=300] [rep=1.05]
//     [f32=models\mnemonic-f32.mnm]
// f32 is for the comparison with bin\chat. with int8 weights the two engines part ways sooner
// or later, at a word where the best two are as good as tied, and then the rest of the
// conversation differs. at full precision they never did
import { readFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { createServer } from 'node:http'
import { Worker, isMainThread, parentPort } from 'node:worker_threads'
import { fileURLToPath } from 'node:url'
import { Session, serve, open, isCached, forget, prune } from './chat-session.js'

if (!isMainThread) serve(parentPort)

const arg = (k, d) => (process.argv.find(a => a.startsWith(k + '=')) || '').slice(k.length + 1) || d
const root = fileURLToPath(new URL('..', import.meta.url))
const model = arg('model', 'models\\mnemonic-q8.mnm').replace(/\\/g, '/'), threads = +arg('threads', 6), max = +arg('max', 300), rep = +arg('rep', 1.05)
const BOS = 32752, USER = 32753, ASSIST = 32754, END = 32756
let bad = 0
const check = (ok, what) => { console.log((ok ? '  ok    ' : '  FAIL  ') + what); if (!ok) bad++ }

// node's workers, dressed up as a browser's
class PageWorker {
  constructor() {
    this.w = new Worker(new URL(import.meta.url))
    this.w.on('message', data => this.onmessage?.({ data }))
    this.w.on('error', err => this.onerror?.({ message: err.message }))
  }
  postMessage(m) { this.w.postMessage(m) }
  terminate() { this.w.terminate() }
}

const para = 'The old lighthouse stood at the end of a narrow road, and every night its keeper climbed the stairs to light the lamp. '
const script = ['Hi! Who are you?', 'What is photosynthesis?', 'Why is that important for animals?', 'Give me three tips for studying.', 'Can you explain the second one?',
  'Write a short story about a dog and a cat.', 'What happens next?', 'thanks', 'What is a black hole?', 'How does the internet work?',
  'Please summarize this: ' + para.repeat(14), 'What was that about?', 'Tell me about the history of Rome.', 'ok', 'What causes the seasons?', 'How do I make bread?',
  'And how long does it take?', 'What is this? ' + para.repeat(60) + 'Tell me what the keeper lights.', 'Who are you?', 'List the planets.']

if (isMainThread) {
  await conversation()
  await native()
  await page()
  console.log(bad ? '  SOME CHECKS FAILED' : '  all passed')
  process.exit(bad ? 1 : 0)
}

// an engine driven from this thread, so everything can be looked at
async function engine(model) {
  const module = new WebAssembly.Module(readFileSync(root + 'site/engine.wasm'))
  const mem = new WebAssembly.Memory({ initial: 64, maximum: 65536, shared: true })
  const e = new WebAssembly.Instance(module, { env: { mem } }).exports
  const put = b => { const p = e.alloc(b.length); new Uint8Array(mem.buffer, p, b.length).set(b); return p }
  const tok = readFileSync(root + 'datasets/tokenizer.bin'), file = readFileSync(root + model)
  e.tok_load(put(tok), tok.length)
  if (e.eng_load(put(file), file.length) !== 1) throw new Error("can't load " + model)
  const helpers = Array.from({ length: threads - 1 }, () => new PageWorker())
  helpers.forEach((w, n) => w.postMessage({ job: 'help', module, mem, n }))
  while (Atomics.load(new Int32Array(mem.buffer, 320, 1), 0) < threads - 1) await new Promise(r => setTimeout(r, 5))
  e.set_threads(threads)
  return { e, mem, helpers }
}

async function conversation() {
  const { e, mem, helpers } = await engine(model)
  // every token that's fed or picked goes past here
  const log = { fed: [], picks: [], top: 0, endless: false }
  const seen = { ...e,
    eng_step(t, want) { log.fed.push(t); e.eng_step(t, want); log.top = Math.max(log.top, e.eng_get(12)) },
    samp_pick(...a) { const t = log.endless ? 1000 + log.picks.length : e.samp_pick(...a); log.picks.push(t); return t } }
  const s = new Session(seen, mem), T = s.ctx, cold = { temp: 0, max, rep }
  const say = (text, stopped, opts = cold) => {
    const got = { text: '', events: [], cut: null, trimmed: null, readings: 0 }
    log.fed = []; log.picks = []
    const r = s.send(text, opts, {
      reading: (done, total) => { got.readings++; got.last = [done, total] },
      token: t => { got.text += t }, cut: c => { got.cut = c }, trimmed: t => { got.trimmed = t } }, stopped)
    return { ...r, ...got, reply: log.picks.filter(t => t < BOS), fed: log.fed }
  }
  const decode = toks => new TextDecoder().decode(Uint8Array.from(toks.flatMap(t => [...s.bytes(t)])))
  // what the model would say next, all of it, as bits. <|user|> is just some token to ask with
  const bits = () => {
    const at = s.pos
    e.eng_step(USER, 1)
    const l = new Uint32Array(mem.buffer, e.eng_get(24), e.eng_get(6)).slice()
    e.eng_rewind(at)
    return l
  }
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i])

  // the long conversation. all = every exchange as tokens
  const all = [], turns = []
  let wrong = '', refills = 0
  const need = (ok, i, what) => { if (!ok && !wrong) wrong = `turn ${i + 1}: ${what}` }
  for (const [i, q] of script.entries()) {
    const was = all.length, r = say(q)
    turns.push(r)
    const h = s.hist, ex = h.slice(h.lastIndexOf(USER))
    all.push(ex)
    need(h.length === s.pos && h.length <= T && r.used === h.length, i, `${h.length} tokens in the history, ${s.pos} in the cache, room for ${T}`)
    need(same(h, [BOS, ...all.slice(-r.exchanges).flat()]), i, `the history isn't <|bos|> and the last ${r.exchanges} exchanges`)
    need(same(ex.slice(ex.indexOf(ASSIST) + 1), [...r.reply, END]) && decode(r.reply) === r.text, i, "the reply that was shown isn't the one in the history")
    need(r.last[0] === r.last[1] && r.readings === r.read, i, 'the reading was counted wrong')
    need(!r.trimmed || r.trimmed.kept === r.exchanges - 1, i, 'wrong count of what was dropped')
    // dropping everything is only right when even the last exchange has no room
    if (r.trimmed && !r.trimmed.kept) need(all[was - 1].length > T - (ex.indexOf(ASSIST) + 1) - Math.min(max, 512, T >> 2) - 2, i, 'dropped an exchange that fit')
    // a refilled cache against one filled from nothing
    if (r.trimmed && h.length < T) {
      const a = bits()
      e.eng_reset()
      h.forEach(t => e.eng_step(t, 0))
      need(same(a, bits()), i, "the cache isn't what its history gives")
      refills++
    }
  }
  const trims = turns.flatMap((r, i) => r.trimmed ? [i + 1] : [])
  const ends = turns.map(r => r.end)
  check(!wrong, `${script.length} turns, ${turns.reduce((n, r) => n + r.tokens, 0)} reply tokens: ` + (wrong ||
    `history and cache agree after every one, at most ${log.top} of ${T} tokens, trimmed at turns ${trims}, ${ends.filter(x => x === 'max').length} replies cut at ${max}`))
  check(trims.length > 1 && refills > 1 && turns.every(r => r.exchanges > 0) && turns.filter(r => r.trimmed?.kept).length > 1,
    `it did trim, and kept ${turns.filter(r => r.trimmed).map(r => r.trimmed.kept)} exchanges, never starting over while one still fit`)

  // too long: both ends arrive, and cut tells exactly what didn't
  {
    const r = turns.find(r => r.cut), q = script[turns.indexOf(r)]
    const { from, to } = r.cut
    check(r.exchanges > 0 && decode(r.fed).includes('What is this?') && decode(r.fed).includes('Tell me what the keeper lights.<|end|><|assistant|>'),
      `a message of ${q.length} characters lost ${to - from} in the middle, the question at its end got there`)
    const long = {
      words: 'Start here. ' + para.repeat(80) + 'What did I just say?',
      chinese: '这是一个很长的句子没有空格'.repeat(300) + '问题是什么',
      emoji: '\u{1F600}\u{1F468}\u200D\u{1F469}'.repeat(900),
      'one word': 'abcdefghij'.repeat(3000),
      'half pairs': 'x \ud83d y\udc00 '.repeat(3000),
      '3 MB': 'First line.\n' + para.repeat(26000) + '\nWhat was the first line?',
    }
    const wrong = []
    for (const [name, text] of Object.entries(long)) {
      const { toks, cut } = s.fit(text)
      const want = text.slice(0, cut.from) + '\n...\n' + text.slice(cut.to)
      if (toks.length > (T >> 1) - 1 || toks.length < (T >> 1) - 80 || !(cut.from > 0 && cut.to > cut.from && cut.to < text.length) || decode(toks) !== want.toWellFormed()) wrong.push(name)
    }
    check(!wrong.length, `messages of words, chinese, emoji, one word, broken pairs and 3 MB are cut to what cut says, in half the context` + (wrong.length ? `, wrong: ${wrong}` : ''))
    // right at the limit nothing is lost
    let text = para.repeat(40)
    while (s.encode(new TextEncoder().encode(text)).length > (T >> 1) - 1) text = text.slice(0, -1)
    check(!s.fit(text).cut && s.fit(text + ' one two three').cut, `${s.fit(text).toks.length} tokens still fit whole, a little more doesn't`)
  }

  // stopped while reading: as if the message was never sent
  {
    s.reset()
    say('Hi! Who are you?')
    const hist = s.hist.slice(), was = bits(), want = say('What can you do?')
    const back = () => { s.hist = hist.slice(); e.eng_rewind(hist.length) }
    let ok = true
    for (const after of [0, 1, 50, 300]) {
      back()
      let asked = 0
      const r = say(para.repeat(15), () => asked++ >= after)
      ok &&= r.end === 'unread' && r.read === after && r.tokens === 0 && r.text === '' && same(s.hist, hist) && s.pos === hist.length && same(was, bits())
      ok &&= r.exchanges === 1 && say('What can you do?').text === want.text
    }
    check(ok, 'stopped after 0, 1, 50 and 300 tokens of reading: the message is gone and the next reply is the same as without it')

    // a stop that comes in while the last token is being read
    back()
    let late = false
    const lr = s.send('What can you do?', { temp: 0, max, rep }, { reading: (done, total) => { late = done === total } }, () => late)
    check(lr.end === 'unread' && lr.tokens === 0 && lr.read > 0 && same(s.hist, hist) && s.pos === hist.length && same(was, bits()) && say('What can you do?').text === want.text,
      `stopped during the last of ${lr.read} tokens of reading: gone too`)

    // and while a trimmed history is being read again
    s.reset()
    for (const q of script.slice(1, 5)) say(q)
    while (s.hist.length + 300 <= T) say('Tell me more.')
    let asked = 0
    const r = say(para.repeat(8), () => asked++ >= 20), left = s.hist.slice()
    const ok2 = r.trimmed && r.trimmed.kept > 0 && r.end === 'unread' && s.pos === 20 && left.length > 20 && r.exchanges === r.trimmed.kept
    const r2 = say('ok')
    check(ok2 && s.pos === s.hist.length && same(s.hist.slice(0, left.length), left) && r2.read === left.length - 20 + 3 + s.encode(new TextEncoder().encode('ok')).length,
      `stopped 20 tokens into reading ${left.length} again after a trim: the rest was read with the next message`)
  }

  // stopped while writing, and cut by max: what was shown is in the history, <|end|> behind it
  {
    const ok = [1, 2, 25].map(n => {
      s.reset()
      let asked = 0
      const pre = 1 + 1 + s.encode(new TextEncoder().encode('What is a black hole?')).length + 2
      const r = say('What is a black hole?', () => asked++ >= pre + n)
      const m = (s.reset(), say('What is a black hole?', undefined, { ...cold, max: n }))
      return r.end === 'stopped' && m.end === 'max' && r.tokens === n && m.tokens === n && r.text === m.text &&
        same(s.hist.slice(-n - 1), [...m.reply, END]) && s.pos === s.hist.length
    })
    check(ok.every(Boolean), 'a reply stopped or cut by max after 1, 2 and 25 tokens is whole in the history' + (ok.every(Boolean) ? '' : ` ${ok}`))
    // a reply that never ends on its own gets the whole rest of the context, <|end|> in the
    // last slot, and the next message has to make room for itself
    const full = ['Hi!', para.repeat(9), para.repeat(30)].map(q => {
      s.reset()
      say('What is a black hole?', undefined, { ...cold, max: 100 })
      log.endless = true
      const r = say(q, undefined, { temp: 0, max: 5000 })
      log.endless = false
      const h = s.hist, whole = r.end === 'context' && h.length === T && s.pos === T && r.used === T && same(h.slice(-r.tokens - 1), [...r.reply, END])
      const next = say('thanks')
      return whole && next.trimmed && next.end !== 'unread' && s.pos === s.hist.length && s.pos <= T
    })
    check(full.every(Boolean) && log.top === T, `an endless reply stops when all ${T} slots are full, <|end|> in the last one, and the talk goes on` + (full.every(Boolean) ? '' : ` ${full}`))
  }

  // the two numbers of the penalty
  {
    const run = opts => { s.reset(); return say('What is a black hole?', undefined, { temp: 0, max: 250, ...opts }).reply }
    const none = run({ rep: 1 }), off = run({ rep: 1.3, window: 0 }), small = run({ rep: 1.1, window: 64 }), wide = run({ rep: 1.1, window: 512 }), all = run({ rep: 1.1, window: Infinity })
    check(same(none, off) && !same(none, small) && !same(small, wide) && same(wide, all) && same(run({}), run({ rep: 1.05, window: 64 })),
      'rep and window both count: window 0 is off, 64 and 512 differ, the default is 1.05 over 64')
  }
  helpers.forEach(w => w.terminate())
}

// the same lines here and in bin\chat, through a few trims
async function native() {
  const f32 = arg('f32', 'models\\mnemonic-f32.mnm').replace(/\\/g, '/')
  const { e, mem, helpers } = await engine(f32)
  const s = new Session(e, mem), max = 90
  const lines = ['Hi! Who are you?', 'Please summarize this: ' + para.repeat(14), 'What was that about?', 'What is photosynthesis?', 'What is this? ' + para.repeat(12),
    'Give me three tips for studying.', 'Can you explain the second one?', 'And this? ' + para.repeat(13), 'thanks', 'What is a black hole?']
  const here = lines.map(q => {
    let text = '', trimmed = false
    const r = s.send(q, { temp: 0, max }, { token: t => { text += t }, trimmed: () => { trimmed = true } })
    return { text: text + (r.end === 'context' ? ' ...' : ''), n: r.tokens, trimmed }
  })
  const out = execFileSync(root + 'bin/chat.exe', ['model=' + f32, 'temp=0', 'max=' + max, 'threads=' + threads], { cwd: root, input: lines.join('\n') + '\n' }).toString()
  const there = out.split('\x1b[1;36m> ').slice(1, lines.length + 1).map(t => ({
    text: t.slice(t.lastIndexOf('\x1b[0m  ') + 6, t.lastIndexOf('\r\n\x1b[90m')).replace(/\r\n/g, '\n'), n: +t.match(/\[(\d+) tokens/)[1], trimmed: t.includes('(context full') }))
  const off = here.findIndex((h, i) => JSON.stringify(h) !== JSON.stringify(there[i])), trims = here.flatMap((h, i) => h.trimmed ? [i + 1] : [])
  check(off < 0 && there.length === lines.length && trims.length > 1, `${lines.length} turns, ${here.reduce((n, h) => n + h.n, 0)} reply tokens, trimmed at ${trims}: ` +
    (off < 0 ? 'bin\\chat says and drops exactly the same' : `turn ${off + 1} differs, here ${JSON.stringify(here[off])}, bin\\chat ${JSON.stringify(there[off])}`))
  helpers.forEach(w => w.terminate())
}

// as a page does it: workers, downloads, messages back and forth
async function page() {
  const files = { '/engine.wasm': root + 'site/engine.wasm', '/tokenizer.bin': root + 'datasets/tokenizer.bin', '/model': root + model }
  let gets = 0, slow = false, broken = null, drop = true
  const server = createServer((q, a) => {
    const f = files[q.url === '/bad' ? '/model' : q.url]
    if (!f) return a.writeHead(404).end()
    const b = readFileSync(f)
    if (q.url === '/bad') b.fill(0, 0, 64)
    if (q.url === '/model' || q.url === '/bad') gets++
    a.writeHead(200, { 'content-length': b.length })
    if (q.url === broken) {
      a.write(b.subarray(0, 100))
      return drop && setTimeout(() => a.destroy(), 50)
    }
    if (slow && q.url === '/model') return a.write(b.subarray(0, 1 << 20))
    a.end(b)
  }).listen(0, '127.0.0.1')
  await new Promise(r => server.on('listening', r))
  const at = p => `http://127.0.0.1:${server.address().port}${p}`
  const bytes = readFileSync(files['/model']).length
  const how = { worker: () => new PageWorker(), engine: at('/engine.wasm'), tokenizer: at('/tokenizer.bin'), model: { url: at('/model'), bytes }, threads }
  const code = p => p.then(() => 'fine', err => err.code)

  const seen = []
  const chat = await open({ ...how, progress: (got, total, cached) => seen.push([got, total, cached]) })
  check(seen.length > 1 && seen.at(-1).join() === [bytes, bytes, false].join() && chat.threads === threads && chat.info.ctx > 0,
    `open() loads ${chat.info.layers} layers, ${chat.info.quant}, ctx ${chat.info.ctx}, on ${chat.threads} threads, ${seen.length} progress reports`)

  let text = '', count = 0
  const say = (q, opts, on) => { text = ''; count = 0; return chat.send(q, { temp: 0, rep: 1.05, ...opts }, { token: (t, n) => { text += t; count = n }, ...on }) }
  let r = await say('Hi! Who are you?', { max: 60 })
  const hello = text
  const nat = execFileSync(root + 'bin/chat.exe', ['model=' + model, 'temp=0', 'max=60', 'threads=' + threads], { cwd: root, input: 'Hi! Who are you?\n' }).toString()
  check(r.end === 'done' && count === r.tokens && r.rate > 0 && nat.includes('\x1b[0m  ' + hello.replace(/\n/g, '\r\n') + '\r\n'), `"${hello}", ${r.tokens} tokens at ${r.rate.toFixed(0)} a second, like bin\\chat`)

  // stop during the reading
  const long = para.repeat(15)
  let reads = [], t0 = 0
  r = await say(long, {}, { reading: (done, total) => { reads.push(done); if (done > 10 && !t0) { t0 = performance.now(); chat.stop() } } })
  const wait = performance.now() - t0
  check(r.end === 'unread' && r.read < 200 && text === '' && r.exchanges === 1 && !chat.busy, `stop() during the reading worked ${wait.toFixed(0)} ms later, after ${r.read} tokens`)
  r = await say('What can you do?', { max: 40 })
  check(r.exchanges === 2 && r.tokens > 0 && r.end !== 'stopped', 'and the next message isn\'t stopped by it')
  // stop right after sending, before the worker has even seen the message
  const p = say(long)
  chat.stop()
  r = await p
  check(r.end === 'unread' && r.read === 0, 'stop() right after send() counts too')

  const busy = say('What is a black hole?', { max: 300 }, { token: (t, n) => { count = n; if (n === 10) chat.stop() } })
  check(await code(chat.send('hello')) === 'busy', 'a second send() is refused while one is going')
  r = await busy
  check(r.end === 'stopped' && r.tokens >= 10 && r.tokens < 100, `stop() while writing ended it at ${r.tokens} tokens`)

  // a new chat in the middle of a reply
  let fewer, anew
  const cut = await say('What is a black hole?', { max: 300 }, { token: (t, n) => { if (n === 10) { fewer = chat.setThreads(2); anew = chat.reset() } } })
  await anew
  check(cut.end === 'stopped' && await fewer === 2 && chat.threads === 2, `reset() ends the reply first (${cut.end} at ${cut.tokens} tokens), setThreads() waits for it`)
  await chat.setThreads(threads)
  r = await say('Hi! Who are you?', { max: 60 })
  check(text === hello && r.exchanges === 1, 'and the new conversation starts clean')

  const cutoff = chat.send(long)
  chat.close()
  const after = code(chat.send('hello'))     // before the first one has even rejected
  check(await code(cutoff) === 'closed' && await after === 'closed' && await code(chat.send('hello')) === 'closed', 'close() ends what was going on, and nothing works after it')

  // things that go wrong
  const wrong = [
    await code(open({ ...how, model: { url: at('/nothing'), bytes } })), await code(open({ ...how, model: { url: at('/model'), bytes: bytes - 5 } })),
    await code(open({ ...how, model: { url: at('/model'), bytes: bytes + 64 } })), await code(open({ ...how, model: { url: at('/tokenizer.bin'), bytes: readFileSync(files['/tokenizer.bin']).length } })),
    await code(open({ ...how, engine: at('/nothing') })), await code(open({ ...how, engine: at('/tokenizer.bin') }))]
  check(wrong.join() === 'download,download,download,model,download,simd', `a missing, too big, too small and wrong model, a missing and a broken engine: ${wrong}`)
  slow = true
  const stop = new AbortController()
  const half = code(open({ ...how, signal: stop.signal, progress: () => stop.abort() }))
  check(await half === 'closed', 'a signal cancels the download')
  slow = false

  // the connection goes, or the signal comes, halfway through each file
  const half2 = []
  for (const url of ['/engine.wasm', '/tokenizer.bin', '/model']) {
    broken = url
    half2.push(await code(open(how)))
  }
  broken = '/engine.wasm'
  drop = false
  const quit = new AbortController()
  setTimeout(() => quit.abort(), 200)
  half2.push(await code(open({ ...how, signal: quit.signal })))
  broken = null
  half2.push(await code(open({ ...how, engine: 'http://127.0.0.1:1/e' })), await code(open({ ...how, tokenizer: 'http://127.0.0.1:1/t' })))
  check(half2.join() === 'download,download,download,closed,download,download', `dropped engine, tokenizer and model, a cancel inside the engine, two unreachable: ${half2}`)

  // what gets kept. the worker's side of the cache, so the load runs right here
  const kept = new Map()
  globalThis.caches = { open: async () => ({ match: async u => kept.has(u) ? new Response(kept.get(u), { headers: { 'content-length': kept.get(u).byteLength } }) : undefined,
    put: async (u, r) => { kept.set(u, await r.arrayBuffer()) }, delete: async u => kept.delete(u) }) }
  const load = url => new Promise(resolve => {
    const port = { postMessage: m => { if (!m.event) resolve(m.code || 'fine') } }
    serve(port)
    port.onmessage({ data: { job: 'load', id: 1, module: new WebAssembly.Module(readFileSync(files['/engine.wasm'])),
      mem: new WebAssembly.Memory({ initial: 256, maximum: 65536, shared: true }), stop: new Int32Array(1), tokenizer: how.tokenizer,
      model: { url: at(url), bytes }, helpers: 0, threads: 1 } })
  })
  gets = 0
  const tries = [await load('/bad'), kept.size, await load('/bad'), gets]
  kept.set(at('/model'), new ArrayBuffer(bytes))         // a bad copy from before
  tries.push(await load('/model'), kept.size, await load('/model'), kept.size, await load('/model'), gets)
  check(tries.join() === 'model,0,model,2,model,0,fine,1,fine,3', `a bad file is not kept and a bad copy is thrown out, a good one is kept and used: ${tries}`)

  // the page's half of the browser cache, on a stand-in
  const box = new Map([['a', 5], ['b', 6], ['old', 7]])
  globalThis.caches = { open: async () => ({ match: async u => box.has(u) ? new Response('', { headers: { 'content-length': box.get(u) } }) : undefined,
    delete: async r => box.delete(r.url || r), keys: async () => [...box.keys()].map(url => ({ url })) }) }
  const models = [{ url: 'a', bytes: 5 }, { url: 'b', bytes: 66 }]
  const has = [await isCached(models[0]), await isCached(models[1])]
  await prune(models)
  await forget(models[0])
  check(has.join() === 'true,false' && [...box.keys()].join() === 'b', 'isCached, prune and forget')
  server.closeAllConnections()
  server.close()
}
