import './style.css'
import { Dictionary, keys, normalize, type Sample } from './decoder.ts'
import { loadEncoder } from './runtime.ts'
import { draw, example } from './trace.ts'
import { wordEdit, keyEdit, type Selection } from './editor.ts'
import { Challenge, ROUND_SIZE, clock } from './challenge.ts'

const get = <T extends HTMLElement = HTMLElement>(selector: string) => document.querySelector<T>(selector)!
const board = get('#keyboard')
const canvas = get<HTMLCanvasElement>('canvas')
const text = get<HTMLTextAreaElement>('#text')
const copy = get<HTMLButtonElement>('#copy')
const clear = get<HTMLButtonElement>('#clear')
const undo = get<HTMLButtonElement>('[data-action=undo]')
const shift = get('[data-action=shift]')
const notice = get('#notice')
const dialog = get<HTMLDialogElement>('dialog')
const letters = new Map<string, HTMLButtonElement>()
const examples = document.querySelectorAll<HTMLButtonElement>('.examples button')
const history: Selection[] = []
const mode = get<HTMLButtonElement>('#mode')
const skip = get<HTMLButtonElement>('#skip')
const feedback = get('#feedback')
const timer = get('#timer')

let predict: Awaited<ReturnType<typeof loadEncoder>> | undefined
let dictionary: Dictionary
let revision = 0
let pointer: number | null = null
let samples: Sample[] = []
let activeKey = ''
let moved = false
let uppercase = false
let replacement: Selection | undefined
let frame = 0
let round: Challenge | undefined
let timerId: number | undefined
let swipeStart = 0
let pending = false

const suggestions = Array.from({ length: 3 }, () => {
  const button = document.createElement('button')
  button.onclick = () => {
    if (!round) return choose(button.textContent!, button)
    round.correct(button.textContent!, performance.now())
    updateChallenge()
  }
  get('#predictions').append(button)
  return button
})

function showWords(words: string[], selected = -1) {
  suggestions.forEach((button, i) => {
    const word = words[i]
    button.textContent = word ?? '—'
    button.disabled = !word
    button.setAttribute('aria-pressed', String(selected === i))
    button.style.fontSize = word?.length > 10 ? 'clamp(10px, 2.6vw, 15px)' : ''
  })
}

function selection(): Selection {
  return { text: text.value, start: text.selectionStart, end: text.selectionEnd }
}

function tools() {
  clear.disabled = copy.disabled = text.value.length === 0
  undo.disabled = history.length === 0
}

function remember() {
  history.push(selection())
  if (history.length > 100) history.shift()
}

function setText(edit: Selection) {
  text.value = edit.text
  text.setSelectionRange(edit.end, edit.end)
  if (edit.end === edit.text.length) text.scrollTop = text.scrollHeight
  tools()
}

function setShift(value: boolean) {
  uppercase = value
  shift.setAttribute('aria-pressed', String(value))
}

function choose(word: string, button: HTMLButtonElement) {
  const old = replacement ?? selection()
  const preserveCase = replacement && /[A-Z]/.test(replacement.text[replacement.start])
  const edit = wordEdit(old, word, uppercase || !!preserveCase)
  if (text.value !== edit.text) remember()
  setText(edit)
  replacement = edit
  letters.forEach(button => button.classList.remove('lit'))
  for (const c of word) light(c)
  suggestions.forEach(b => b.setAttribute('aria-pressed', String(b === button)))
  setShift(false)
}

function render(points: Sample[]) {
  samples = points
  draw(canvas, samples)
}

function reset() {
  revision++
  pending = false
  cancelAnimationFrame(frame)
  pointer = null
  replacement = undefined
  notice.textContent = ''
  examples.forEach(button => button.classList.remove('active'))
  letters.forEach(button => button.classList.remove('lit'))
  render([])
  showWords([])
}

function type(key: string) {
  if (round) {
    notice.textContent = 'Swipe through the letters in one gesture.'
    return
  }
  reset()
  if (key === 'shift') return setShift(!uppercase)
  if (key === 'undo') {
    const previous = history.pop()
    if (previous) setText(previous)
    return
  }
  const input = selection()
  const cap = uppercase || !input.text.slice(0, input.start).trim() ||
    /[.!?\n]\s*$/.test(input.text.slice(0, input.start))
  const edit = keyEdit(input, key.length === 1 && cap ? key.toUpperCase() : key)
  if (edit.text !== input.text) remember()
  setText(edit)
  setShift(false)
}

function light(letter: string) {
  letters.get(letter)?.classList.add('lit')
}

async function infer(preview: boolean) {
  if (!predict) {
    notice.textContent = 'The model is not ready yet. You can still tap individual keys.'
    return
  }
  const token = revision
  pending = true
  try {
    const xy = normalize(samples)
    const start = performance.now()
    const words = await predict(xy, dictionary)
    if (revision !== token) return
    const ms = performance.now() - start
    get('#speed span').textContent = ms.toFixed(1) + ' ms'
    if (round) {
      round.predict(words, swipeStart, performance.now())
      updateChallenge()
      return
    }
    showWords(words, preview ? 0 : -1)
    if (!preview) choose(words[0], suggestions[0])
  } catch {
    if (token === revision) notice.textContent = 'Couldn’t read this gesture. Try a longer swipe.'
  } finally {
    if (token === revision) pending = false
  }
}

function switchMode(next?: Challenge) {
  reset()
  clearInterval(timerId)
  round = next
  const playing = !!round
  get('main').classList.toggle('playing', playing)
  get('h1').textContent = playing ? 'Swipe Challenge' : 'Swipe keyboard'
  get('.intro p').textContent = playing
    ? 'Swipe 10 words. Release between words.'
    : 'Swipe across letters and release between words.'
  get('#mode span').textContent = playing ? 'Free typing' : 'Swipe Challenge'
  get('#mode use').setAttribute('href', playing ? '#back' : '#target')
  get('.composer').hidden = playing
  get('.examples').hidden = playing
  get('#challenge').hidden = !playing
  get('.deck').hidden = false
  get('#keyboard [data-action=shift]').toggleAttribute('disabled', playing)
  get('#keyboard [data-action=delete]').toggleAttribute('disabled', playing)
  get('#speed span').textContent = '— ms'
  if (round) {
    timer.textContent = clock(0)
    updateChallenge()
  } else {
    feedback.hidden = true
    get('#predictions').hidden = false
  }
}

function updateChallenge() {
  if (!round) return
  const { target, choices, answers, results } = round
  const missed = choices.length > 0
  if (!missed) reset()
  skip.hidden = !missed
  timer.hidden = !!results
  get('#prompt').hidden = !!results
  get('#results').hidden = !results
  get('.deck').hidden = !!results
  get('#position').textContent = results ? 'Challenge complete' : `Word ${answers.length + 1} of ${ROUND_SIZE}`
  if (results) {
    clearInterval(timerId)
    get('#accuracy').textContent = results.accuracy + '%'
    get('#wpm').textContent = results.wpm.toFixed(1)
    get('#elapsed').textContent = clock(results.ms)
    const groups = { first: 'First try', corrected: 'Corrected', skipped: 'Skipped' } as const
    get('#breakdown').replaceChildren(...Object.entries(groups).map(([outcome, title]) => {
      const words = answers.filter(a => a.outcome === outcome).map(a => a.word)
      const row = document.createElement('div')
      const label = document.createElement('strong')
      label.textContent = title + ' · ' + words.length
      row.append(label, words.join(', ') || '—')
      return row
    }))
    return
  }

  get('#word').textContent = target
  get('#progress').replaceChildren(...Array.from({length: ROUND_SIZE}, (_, i) => {
    const bar = document.createElement('span')
    bar.className = answers[i]?.outcome ?? (i === answers.length ? 'current' : '')
    return bar
  }))
  get('#predictions').hidden = !missed
  feedback.hidden = missed
  if (missed) {
    showWords(choices)
    suggestions.forEach((b, i) => {
      b.disabled = choices[i] !== target
      b.setAttribute('aria-pressed', String(!b.disabled))
    })
    notice.textContent = choices.includes(target)
      ? `Read “${choices[0]}”. Tap “${target}” or swipe again.`
      : `Read “${choices[0]}”. Swipe again or skip this word.`
  } else {
    const last = answers.at(-1)
    const labels = { first: 'First try', corrected: 'Corrected', skipped: 'Skipped' }
    feedback.textContent = last ? `${labels[last.outcome]} · ${last.word}` : 'Your first swipe starts the clock.'
  }
}

function startChallenge() {
  switchMode(new Challenge(dictionary.words))
  timerId = window.setInterval(() => {
    if (round) timer.textContent = clock(round.elapsed(performance.now()))
  }, 100)
}

mode.onclick = () => round ? switchMode() : startChallenge()
get('#restart').onclick = startChallenge
skip.onclick = () => {
  if (!round || pending || pointer !== null) return
  round.skip(performance.now())
  updateChallenge()
}

function preview(button: HTMLButtonElement) {
  reset()
  button.classList.add('active')
  const word = button.textContent!
  const path = example(word)
  const start = performance.now()
  const duration = matchMedia('(prefers-reduced-motion: reduce)').matches ? 1 : 1150
  function step(now: number) {
    const fraction = Math.min(Math.max(0, now - start) / duration, 1)
    render(path.slice(0, 1 + Math.floor(fraction * path.length)))
    for (const c of word) {
      const [x, y] = keys.get(c)!
      if (samples.some(p => Math.hypot(p.x * 10 - x, p.y * 3 - y) < .12)) light(c)
    }
    if (fraction < 1) frame = requestAnimationFrame(step)
    else void infer(true)
  }
  frame = requestAnimationFrame(step)
}

for (const [letter, [x, y]] of keys) {
  const key = document.createElement('button')
  key.className = 'key'
  key.style.left = 'calc(' + (x * 10 - 5) + '% + var(--gap) / 2)'
  key.style.top = 'calc(' + ((y - 0.5) * 100 / 3) + '% + var(--gap) / 2)'
  key.dataset.letter = letter
  const label = document.createElement('span')
  label.textContent = letter.toUpperCase()
  key.append(label)
  key.onclick = event => { if (event.detail === 0) type(letter) }
  letters.set(letter, key)
  board.append(key)
}

function capture(event: PointerEvent) {
  const rect = board.getBoundingClientRect()
  const events = event.getCoalescedEvents?.() ?? []
  if (!events.length) events.push(event)
  for (const e of events) {
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height))
    samples.push({ x, y, t: e.timeStamp })
    if (Math.hypot((x - samples[0].x) * 10, (y - samples[0].y) * 3) > .43) moved = true
  }
  draw(canvas, samples)
}

board.onpointerdown = event => {
  if (event.button !== 0 || !event.isPrimary || pointer !== null) return
  if (round && (pending || round.complete)) return
  if ((event.target as Element).closest('[data-action]')) return
  // Accept contact in the narrow gutters between keys too.
  const rect = board.getBoundingClientRect()
  const x = (event.clientX - rect.left) * 10 / rect.width
  const y = (event.clientY - rect.top) * 3 / rect.height
  const hit = [...keys].find(([, [cx, cy]]) => Math.abs(cx - x) <= .501 && Math.abs(cy - y) <= .5)
  if (!hit) return
  event.preventDefault()
  text.blur()
  if (round) {
    letters.forEach(button => button.classList.remove('lit'))
    render([])
    notice.textContent = ''
    swipeStart = performance.now()
  } else reset()
  pointer = event.pointerId
  board.setPointerCapture(pointer)
  moved = false
  activeKey = hit[0]
  light(activeKey)
  capture(event)
}
board.onpointermove = event => {
  if (event.pointerId !== pointer) return
  capture(event)
  const hit = document.elementFromPoint(event.clientX, event.clientY)?.closest<HTMLElement>('[data-letter]')
  if (hit) light(hit.dataset.letter!)
}
board.onpointerup = event => {
  if (event.pointerId !== pointer) return
  capture(event)
  pointer = null
  if (moved) void infer(false)
  else type(activeKey)
}
board.onpointercancel = board.onlostpointercapture = event => {
  if (event.pointerId === pointer) {
    reset()
    if (round) updateChallenge()
  }
}
new ResizeObserver(() => draw(canvas, samples)).observe(board)

examples.forEach(b => { b.disabled = true; b.onclick = () => preview(b) })
document.querySelectorAll<HTMLButtonElement>('[data-action]').forEach(b => {
  b.onclick = () => type(b.dataset.action!)
})
text.onbeforeinput = remember
text.oninput = () => { reset(); tools() }
text.onpointerdown = () => reset()
clear.onclick = () => {
  reset()
  remember()
  setText({ text: '', start: 0, end: 0 })
}
copy.onclick = async () => {
  try {
    await navigator.clipboard.writeText(text.value)
    get('#copy span').textContent = 'Copied'
    setTimeout(() => { get('#copy span').textContent = 'Copy' }, 1600)
  } catch {
    text.select()
    notice.textContent = 'Text selected. Use your device’s Copy command.'
  }
}
get('#about').onclick = () => dialog.showModal()
dialog.onclick = e => {
  const r = dialog.getBoundingClientRect()
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close()
}

async function boot() {
  showWords([])
  const [wordFile, encoder] = await Promise.all([
    fetch(import.meta.env.BASE_URL + 'words.txt'), loadEncoder(),
  ])
  if (!wordFile.ok) throw Error('Missing dictionary')
  dictionary = new Dictionary((await wordFile.text()).trim().split('\n'))
  await encoder(normalize(example('hello')), dictionary)
  predict = encoder
  mode.disabled = false
  examples.forEach(b => { b.disabled = false })
  get('#ready').textContent = 'On device'
  get('#ready').classList.add('live')
  notice.textContent = ''
  if (!revision) preview(examples[0])
}
boot().catch(error => {
  console.error(error)
  get('#ready').textContent = 'Model unavailable'
  notice.textContent = 'Reload to retry. You can still tap keys or type in the text field.'
})
