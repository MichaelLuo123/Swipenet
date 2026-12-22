import test from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { keys, Dictionary, normalize, ctcScore, probabilities } from '../src/decoder.ts'
import { wordEdit, keyEdit } from '../src/editor.ts'
import { example } from '../src/trace.ts'

test('time interpolation keeps pauses and the last observation per timestamp', () => {
  const xy = normalize([{x:0,y:.5,t:2}, {x:.9,y:.5,t:52}, {x:0,y:.5,t:52}, {x:1,y:.5,t:102}])
  assert.equal(xy.length, 128)
  assert.equal(xy[62], 0)
  assert.equal(xy[126], 1)
  assert.equal(xy[127], .5)
  assert.throws(() => normalize([{x:0,y:0,t:1},{x:1,y:1,t:0}]))
  assert.throws(() => normalize([{x:0,y:0,t:1}]))
})

test('layout and examples share the normalized coordinate system', () => {
  assert.equal(keys.size, 26)
  assert.deepEqual(keys.get('q'), [.5,.5])
  assert.deepEqual(keys.get('m'), [8.004672897196261,2.5])
  const xy = normalize(example('music'))
  assert(Math.abs(xy[0]*10 - keys.get('m')[0]) < 1e-6)
  assert(Math.abs(xy[126]*10 - keys.get('c')[0]) < 1e-6)
})

test('geometry respects swipe direction and keeps dictionary order for identical paths', () => {
  const dict = new Dictionary(['ba', 'ab', 'abb'])
  assert.deepEqual(dict.shortlist(normalize(example('ab'))), ['ab','abb','ba'])
  assert.equal(dict.shortlist(normalize(example('ba')))[0], 'ba')
})

test('CTC sums five paths for ab, but only a blank-separated path for aa', () => {
  const p = probabilities(new Float32Array(3*27))
  assert(Math.abs(ctcScore('ab', p) - Math.log(5/27**3)) < 1e-9)
  assert(Math.abs(ctcScore('aa', p) - Math.log(1/27**3)) < 1e-9)
})

test('CTC predictions rerank the geometric matches', () => {
  const dict = new Dictionary(['ab','ba','abb','bb'])
  const logits = new Float32Array(4*27)
  ;[1,2,0,2].forEach((c,i) => { logits[i*27+c] = 20 })
  const words = dict.rank(normalize(example('ab')), logits)
  assert.equal(words.length, 3)
  assert.equal(words[0], 'abb')
})

test('auto-spacing, capitalization and alternative replacement', () => {
  const first = wordEdit({text:'',start:0,end:0},'hello',false)
  const second = wordEdit({...first, start:first.end}, 'word',false)
  const fixed = wordEdit(second, 'world',false)
  assert.equal(fixed.text, 'Hello world')
  const end = keyEdit({...fixed,start:fixed.end}, '.')
  assert.equal(wordEdit(end, 'music', false).text, 'Hello world. Music')
  assert.equal(wordEdit({text:'our code!',start:4,end:8},'model',false).text, 'our model!')
})

test('direct edits handle a selection, return and unicode backspace', () => {
  assert.equal(keyEdit({text:'hi there',start:2,end:8},'delete').text, 'hi')
  assert.equal(keyEdit({text:'hi',start:2,end:2},'enter').text, 'hi\n')
  assert.equal(keyEdit({text:'ok👍',start:4,end:4},'delete').text, 'ok')
})

test('deployed words and encoder match the validation and frozen artifacts', () => {
  const hash = path => createHash('sha256').update(readFileSync(path)).digest('hex')
  const report = JSON.parse(readFileSync('results/milestone3/validation.json'))
  const selected = report.comparisons.find(c => c.size === 20000)
  assert.equal(hash('web/public/words.txt'), selected.wordlist_sha256)
  const list = readFileSync('web/public/words.txt','utf8').trim().split('\n')
  assert.equal(new Set(list).size, 20000)
  assert(list.every(w => /^[a-z]{2,}$/.test(w)))
  const frozen = JSON.parse(readFileSync('results/milestone2/frozen.json'))
  assert.equal(hash('results/milestone2/swipenet.onnx'), frozen.run_sha256['swipenet.onnx'])
})
