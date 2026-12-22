// Supply normalized validation arrays in memory, never through the static site.
import { chromium } from 'playwright'
import { readFileSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'

const read = name => readFileSync('artifacts/web/' + name, 'utf8')
const { xy, runs } = JSON.parse(read('validation.json'))
const browser = await chromium.launch({ channel: process.env.CHROME_CHANNEL || 'chrome' })
try {
  const page = await browser.newPage()
  page.on('pageerror', console.error)
  page.on('console', msg => { if (msg.type() === 'error') console.error(msg.text()) })
  // Isolate timing from the interactive page's initial example and model warm-up.
  await page.goto('http://127.0.0.1:5173/tests/benchmark.html')
  const samples = await page.evaluate(async ({ xy, lists }) => {
    const { loadEncoder } = await import('/src/runtime.ts')
    const { Dictionary } = await import('/src/decoder.ts')
    const predict = await loadEncoder()
    const dictionaries = lists.map(words => new Dictionary(words))
    const paths = new Float32Array(xy)
    const rows = lists.map(() => [])
    for (let i = -32; i < paths.length / 128; i++) {
      const pos = Math.max(i, 0) * 128
      const swipe = paths.subarray(pos, pos + 128)
      for (const j of (i % 2 === 0 ? [0, 1] : [1, 0])) {
        const start = performance.now()
        const words = await predict(swipe, dictionaries[j])
        const ms = performance.now() - start
        if (i >= 0) rows[j].push({ words, ms })
      }
    }
    return rows
  }, { xy, lists: runs.map(({ size }) => read(size + '.txt').trim().split('\n')) })
  const comparisons = samples.map((rows, j) => {
    const { size, ranked, scores } = runs[j]
    const times = rows.map(row => row.ms).sort((a,b) => a-b)
    return {
      size, validation: scores,
      wordlist_sha256: createHash('sha256').update(read(size + '.txt')).digest('hex'),
      top1_matches: rows.filter(({ words }, i) => words[0] === ranked[i][0]).length,
      ordered_top3_matches: rows.filter(({ words }, i) => words.join() === ranked[i].join()).length,
      median_ms: +((times[times.length/2-1] + times[times.length/2]) / 2).toFixed(3),
      p95_ms: +times[Math.ceil(times.length * .95) - 1].toFixed(3),
    }
  })
  const result = { chrome: browser.version(), platform: process.platform, arch: process.arch,
    wasm_threads: 1, warmup_per_size: 32, batch_size: 1, comparisons }
  console.log(result.comparisons.map(c => JSON.stringify(c)))
  writeFileSync('artifacts/web/comparison.json', JSON.stringify(result, null, 2) + '\n')
  if (comparisons.some(c => c.ordered_top3_matches < c.validation.count)) process.exitCode = 1
} finally {
  await browser.close()
}
