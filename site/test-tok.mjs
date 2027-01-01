// the webassembly tokenizer with both tokenizers, on a small fixed sample, against the
// x86 encoder (bin\tokenize, built first), and what the engine has to turn down.
//   node site\test-tok.mjs
// test.mjs only sees the tokenizer of the model it's given, so this is where the v2
// split gets run
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('..', import.meta.url))
let bad = 0
const check = (ok, what) => { console.log((ok ? '  ok    ' : '  FAIL  ') + what); if (!ok) bad++ }

const mem = new WebAssembly.Memory({ initial: 64, maximum: 4096, shared: true })
const e = new WebAssembly.Instance(new WebAssembly.Module(readFileSync(root + 'site/engine.wasm')), { env: { mem } }).exports
const put = bytes => { const p = e.alloc(bytes.length); new Uint8Array(mem.buffer, p, bytes.length).set(bytes); return p }
const load = file => e.tok_load(put(file), file.length)

const sample = [
  'Hello, world! It\'s 2026... I\'M sure we\'ve seen y\'all\'s dog, haven\'t we?',
  'x=1234567.891011; in 1999 there were 12 of 100000 ($5,000,000)',
  '  spaces   and\n\n\ttabs\r\n  \r\n   ',
  'naïve café — “quotes” ‘single’ … 😀👍🏽 日本語。你好，世界 Привет γειά ١٢٣٤٥٦ ½²Ⅻ',
  // the wider spaces, 2 and 3 bytes each
  'a\u00a0b\u00a0\u00a0c\u3000\u3000d \u2028e\u2003 12\u00a034',
  'def f(a_1, b=2):\n    return a_1**b  # !!!???\n\n\n',
  'the quick brown fox jumps over the lazy dog. The Quick Brown Fox. THE END',
  'a'.repeat(300) + ' ' + '='.repeat(100) + '\n'.repeat(40) + '7'.repeat(50),
  '', ' ', '\n', "'s",
].map(s => Buffer.from(s))
// broken utf-8: strays, cut off, a surrogate, overlong
sample.push(Buffer.from([0x61, 0x80, 0x62, 0x20, 0xc3, 0x20, 0xe2, 0x80, 0xed, 0xa0, 0x80, 0xc0, 0xaf, 0xff, 0x31, 0xf0, 0x9f]))

mkdirSync(root + 'scratch/toktest', { recursive: true })
const docs = (() => {
  const head = Buffer.alloc(64 + 8 * (sample.length + 1))
  let n = 0
  sample.forEach((d, i) => { head.writeBigUInt64LE(BigInt(n), 64 + 8 * i); n += d.length })
  head.writeBigUInt64LE(BigInt(n), 64 + 8 * sample.length)
  head.write('MNDOCS1', 0)
  head.writeBigUInt64LE(BigInt(sample.length), 8)
  head.writeBigUInt64LE(BigInt(n), 24)
  head.writeBigUInt64LE(64n, 32)
  head.writeBigUInt64LE(BigInt(head.length), 56)
  return Buffer.concat([head, ...sample])
})()
writeFileSync(root + 'scratch/toktest/sample.docs', docs)

const io = e.alloc(1 << 20)            // text in, tokens out halfway up
const encode = b => {
  new Uint8Array(mem.buffer, io, b.length).set(b)
  const n = e.tok_encode(io, b.length, io + (1 << 19))
  return Array.from(new Uint16Array(mem.buffer, io + (1 << 19), n))
}
const decode = t => Buffer.concat(t.map(k => Buffer.from(new Uint8Array(mem.buffer, e.tok_bytes(k), e.tok_len(k)).slice())))
const all = () => JSON.stringify([String(e.tok_hash()), ...sample.map(encode)])

const files = {}, was = {}
for (const name of ['tokenizer', 'tokenizer-v2']) {
  const file = files[name] = readFileSync(root + `datasets/${name}.bin`)
  check(load(file) === 1, `${name}.bin loads`)
  execFileSync(root + 'bin/tokenize.exe', ['scratch\\toktest\\sample.docs', `tok=datasets\\${name}.bin`], { cwd: root })
  const f = readFileSync(root + 'scratch/toktest/sample.tok')
  const x86 = new Uint16Array(f.buffer, f.byteOffset + 64, (f.length - 64) >> 1)
  const got = sample.map(encode)
  const mine = got.flatMap(t => [32752, ...t])          // <|bos|> before every doc
  const at = mine.findIndex((t, i) => t !== x86[i])
  check(at < 0 && mine.length === x86.length && f.readBigUInt64LE(32) === file.readBigUInt64LE(24),
    `${name}: ${sample.length} docs encode to bin\\tokenize's ${x86.length} tokens` + (at < 0 ? '' : `, they part at ${at}`))
  check(got.every((t, i) => decode(t).equals(sample[i])), `${name}: and decode back to the same bytes`)
  was[name] = all()
}
check(was.tokenizer !== was['tokenizer-v2'], 'the two split the sample differently')

const twice = Buffer.from(files['tokenizer-v2'])       // merge 1 made the same as merge 0
twice.copy(twice, 36, 32, 36)
for (const [name, file] of Object.entries(files)) {
  load(file)
  const other = files[name === 'tokenizer' ? 'tokenizer-v2' : 'tokenizer']
  const magic = Buffer.from(other)
  magic.write('MNTOKZR9', 0)
  const turned = [['a wrong magic', magic], ['a file cut by 4 bytes', other.subarray(0, other.length - 4)],
    ['one cut to its header', other.subarray(0, 32)], ['one cut inside the header', other.subarray(0, 20)],
    ['two merges that make one token', twice]]
  for (const [what, f] of turned) check(load(f) === 0 && all() === was[name], `after ${name}: ${what} is refused, and ${name} is still in place`)
}

// a model just big enough to load: one layer, d 64, 256 tokens, all zeros
const model = two => {
  const table = 256 * 64 * 4, layer = (192 + 64 + 128 + 64) * 64 * 4, norms = 3 * 64 * 4
  const f = Buffer.alloc(4096 + (two ? 2 : 1) * table + layer + norms)
  f.write(two ? 'MNMODEL2' : 'MNMODEL1', 0)
  ;[1, 64, 1, 1, 64, 64, 256, 8].forEach((v, i) => f.writeBigUInt64LE(BigInt(v), 8 + 8 * i))
  f.writeDoubleLE(10000, 72)
  if (two) f.writeBigUInt64LE(BigInt(4096 + table), 96)
  return f
}
const eng = f => e.eng_load(put(f), f.length)
check(eng(model(false)) === 1 && eng(model(true)) === 1, 'a small model loads, with one table and with two')
for (const [what, two] of [['one table', false], ['two tables', true]]) {
  const f = model(two)
  f.write('MNMODEL3', 0)
  check(eng(f) === 0, `${what} under a wrong magic is refused`)
  check(eng(model(two).subarray(0, -4)) === 0, `${what}, cut by 4 bytes, is refused`)
}
const mis = model(false)
mis.write('MNMODEL2', 0)
mis.writeBigUInt64LE(BigInt(4096 + 256 * 64 * 4), 96)
check(eng(mis) === 0, 'one table marked as two is too short for that, refused')
check(eng(model(false).subarray(0, 100)) === 0, 'a file cut inside its header is refused')

console.log(bad ? '  SOME CHECKS FAILED' : '  all passed')
process.exit(bad ? 1 : 0)
