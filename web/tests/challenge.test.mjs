import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { Challenge, clock } from '../src/challenge.ts'

const dictionary = readFileSync('web/public/words.txt', 'utf8').trim().split('\n')

test('each challenge draws ten distinct common words without modifying the dictionary', () => {
  const original = dictionary.slice()
  const first = new Challenge(dictionary, () => 0)
  const second = new Challenge(dictionary, () => .9)
  assert.notEqual(first.target, second.target)
  for (let i = 0; i < 10; i++) {
    const word = first.target
    assert(dictionary.indexOf(word) >= 0 && dictionary.indexOf(word) < 300)
    assert.match(word, /^[a-z]{3,7}$/)
    first.predict([word], i * 1000, (i + 1) * 1000)
  }
  assert.equal(new Set(first.answers.map(a => a.word)).size, 10)
  assert.deepEqual(original, dictionary)
  assert.deepEqual(first.results, {accuracy:100, first:10, corrected:0, skipped:0, ms:10000, wpm:60})
})

test('alternative and retry preserve the first top prediction, including after multiple misses', () => {
  const round = new Challenge(dictionary)
  const word = round.target
  round.skip(50)
  round.correct(word, 100)
  round.predict([], 100, 200)
  assert.equal(round.answers.length, 0)
  assert.equal(round.elapsed(500), 0)
  round.predict(['wrong', word], 1000, 1500)
  round.correct('wrong', 1600)
  assert.equal(round.target, word)
  round.correct(word, 1800)
  assert.deepEqual(round.answers[0], {word, firstPrediction:'wrong', outcome:'corrected'})
  round.correct(word, 1801)
  assert.equal(round.answers.length, 1)
  round.predict(['miss'], 2000, 2500)
  round.predict(['retry'], 2600, 2800)
  round.predict([round.target], 2900, 3000)
  assert.equal(round.answers[1].firstPrediction, 'miss')
  assert.equal(round.answers[1].outcome, 'corrected')
  assert.equal(round.elapsed(3100), 2100)
  assert.equal(round.results, undefined)
})

test('elapsed time freezes, skips do not earn speed, and corrections do not earn accuracy', () => {
  const round = new Challenge(dictionary)
  for (let i = 0; i < 8; i++) round.predict([round.target], 500 + i * 1000, 1200 + i * 1000)
  round.predict(['miss', round.target], 9000, 10000)
  round.skip(15000)
  round.predict(['miss', 'other', round.target], 17000, 20000)
  assert(!round.complete)
  round.correct(round.target, 30500)
  assert.deepEqual(round.results, {accuracy:80, first:8, corrected:1, skipped:1, ms:30000, wpm:18})
  round.predict(['stray'], 34000, 35000)
  round.skip(36000)
  assert.equal(round.elapsed(60000), 30000)
  assert.equal(round.answers.length, 10)
  assert.equal(clock(60999), '1:00.9')
})

test('correcting every word still yields zero first-attempt accuracy', () => {
  const round = new Challenge(dictionary)
  for (let i = 0; i < 10; i++) {
    round.predict(['incorrect', round.target], 1000 * i, 1000 * i + 500)
    round.correct(round.target, 1000 * i + 1000)
  }
  assert.equal(round.results.accuracy, 0)
  assert.equal(round.results.corrected, 10)
  assert.equal(round.results.wpm, 60)
  const restarted = new Challenge(dictionary)
  assert.equal(restarted.elapsed(20000), 0)
  assert.equal(restarted.answers.length, 0)
  assert.equal(restarted.results, undefined)
})
