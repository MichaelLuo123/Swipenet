export const ROUND_SIZE = 10

type Outcome = 'first' | 'corrected' | 'skipped'
type Answer = { word: string; firstPrediction: string; outcome: Outcome }

function drawWords(dictionary: string[], random: () => number) {
  // The shipped word list is ordered by frequency. Draw without replacement.
  const pool = [...new Set(dictionary.slice(0, 300).filter(w => w.length >= 3 && w.length <= 7))]
  if (pool.length < ROUND_SIZE) throw Error('Too few common words for a challenge')
  return Array.from({ length: ROUND_SIZE }, () => pool.splice(Math.floor(random() * pool.length), 1)[0])
}

export class Challenge {
  private readonly words: string[]
  private started?: number
  private finished?: number
  private firstPrediction?: string
  readonly answers: Answer[] = []
  choices: string[] = []

  constructor(dictionary: string[], random = Math.random) {
    this.words = drawWords(dictionary, random)
  }

  get target() { return this.words[this.answers.length] }
  get complete() { return this.answers.length === ROUND_SIZE }

  predict(ranked: string[], swipeStart: number, now: number) {
    if (this.complete || !ranked.length) return
    // Only a recognized swipe can start the clock or set this word's first prediction.
    this.started ??= swipeStart
    this.firstPrediction ??= ranked[0]
    this.choices = ranked
    if (ranked[0] === this.target) this.finish(false, now)
  }

  correct(word: string, now: number) {
    if (word === this.target && this.choices.includes(word)) this.finish(false, now)
  }

  skip(now: number) {
    if (this.firstPrediction) this.finish(true, now)
  }

  private finish(skipped: boolean, now: number) {
    const word = this.target
    const firstPrediction = this.firstPrediction!
    const outcome = skipped ? 'skipped' : firstPrediction === word ? 'first' : 'corrected'
    this.answers.push({ word, firstPrediction, outcome })
    this.firstPrediction = undefined
    this.choices = []
    if (this.complete) this.finished = now
  }

  elapsed(now: number) {
    return this.started === undefined ? 0 : (this.finished ?? now) - this.started
  }

  get results() {
    if (this.finished === undefined) return
    const ms = this.elapsed(this.finished)
    const count = (status: Outcome) => this.answers.filter(a => a.outcome === status).length
    const first = count('first'), corrected = count('corrected')
    return {
      accuracy: 100 * first / ROUND_SIZE, first, corrected, skipped: count('skipped'), ms,
      wpm: ms > 0 ? (first + corrected) * 60_000 / ms : 0,
    }
  }
}

export function clock(ms: number) {
  const tenths = Math.floor(ms / 100)
  const seconds = String(Math.floor(tenths / 10) % 60).padStart(2, '0')
  return Math.floor(tenths / 600) + ':' + seconds + '.' + tenths % 10
}
