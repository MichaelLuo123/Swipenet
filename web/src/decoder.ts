export type Sample = { x: number; y: number; t: number }
export const rows = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm']
export const keys = new Map<string, [number, number]>()
// FUTO's staggered English layout, measured in key widths and row heights.
const start = [0.5, 1.0046728971962617, 2.0046728971962617]
rows.forEach((row, i) => [...row].forEach((letter, j) => keys.set(letter, [start[i] + j, i + 0.5])))

export function normalize(points: Sample[]): Float32Array {
  const events: Sample[] = []
  for (const p of points) {
    const prev = events.at(-1)
    if (!Number.isFinite(p.x + p.y + p.t) || (prev && p.t < prev.t)) throw Error('Invalid sample')
    if (prev && prev.t === p.t) events.pop()
    events.push(p)
  }
  if (events.length < 2) throw Error('Swipe across two or more keys')
  const result = new Float32Array(128)
  const first = events[0].t
  const duration = events.at(-1)!.t - first
  const clamp = (v: number) => Math.max(0, Math.min(1, v))
  let j = 1
  for (let i = 0; i < 64; i++) {
    const t = first + duration * i / 63
    while (j < events.length - 1 && events[j].t < t) j++
    const a = events[j - 1], b = events[j]
    const f = (t - a.t) / (b.t - a.t)
    result[2 * i] = clamp(a.x + f * (b.x - a.x))
    result[2 * i + 1] = clamp(a.y + f * (b.y - a.y))
  }
  return result
}

// Visit the ends and nonadjacent samples first to abandon distant templates early.
const order = [0, 31, ...Array.from({ length: 30 }, (_, i) => 1 + (i * 13) % 30)]

function geometry(path: number[][], target: Float32Array, offset = 0) {
  const distances = [0]
  for (let i = 1; i < path.length; i++) {
    const [x, y] = path[i], [u, v] = path[i - 1]
    distances.push(distances[i - 1] + Math.hypot(x - u, y - v))
  }
  for (const i of order) {
    const d = distances.at(-1)! * i / 31
    let j = 1
    while (j < distances.length - 1 && distances[j] < d) j++
    const f = (d - distances[j - 1]) / (distances[j] - distances[j - 1] || 1)
    const weight = (i === 0 || i === 31) ? 2 : 1
    for (let axis = 0; axis < 2; axis++) {
      const a = path[j - 1][axis]
      target[offset++] = weight * (a + f * (path[j][axis] - a))
    }
  }
}

export function probabilities(logits: Float32Array) {
  const p = new Float64Array(logits.length)
  for (let t = 0; t < logits.length; t += 27) {
    let max = -Infinity, sum = 0
    for (let i = t; i < t + 27; i++) max = Math.max(max, logits[i])
    for (let i = t; i < t + 27; i++) sum += p[i] = Math.exp(logits[i] - max)
    for (let i = t; i < t + 27; i++) p[i] /= sum
  }
  return p
}

// Forward algorithm with interleaved blanks. Walk backwards to reuse one time slice.
export function ctcScore(word: string, probs: Float64Array): number {
  const n = word.length * 2 + 1
  const labels = new Uint8Array(n)
  const state = new Float64Array(n)
  for (let i = 0; i < word.length; i++) labels[i * 2 + 1] = word.charCodeAt(i) - 96
  state[0] = 1
  let scale = 0
  for (let t = 0; t < probs.length; t += 27) {
    let max = 0
    for (let s = n - 1; s >= 0; s--) {
      let sum = state[s]
      if (s) sum += state[s - 1]
      if (s > 1 && labels[s] !== labels[s - 2]) sum += state[s - 2]
      state[s] = sum * probs[t + labels[s]]
      max = Math.max(max, state[s])
    }
    if (max < 1e-100 && max > 0) {
      scale += Math.log(max)
      for (let i = 0; i < n; i++) state[i] /= max
    }
  }
  return Math.log(state[n - 1] + state[n - 2]) + scale
}

export class Dictionary {
  readonly words: string[]
  private readonly bank: Float32Array

  constructor(words: string[]) {
    this.words = words
    this.bank = new Float32Array(words.length * 64)
    words.forEach((word, i) => geometry([...word].map(c => keys.get(c)!), this.bank, i * 64))
  }

  shortlist(xy: Float32Array) {
    const path = Array.from({ length: 64 }, (_, i) => [xy[i * 2] * 10, xy[i * 2 + 1] * 3])
    const query = new Float32Array(64)
    geometry(path, query)
    const k = Math.min(64, this.words.length)
    const ids = new Uint32Array(k)
    const costs = new Float64Array(k).fill(Infinity)
    // Keep a sorted shortlist. Partial sums are lower bounds on squared distance.
    for (let i = 0; i < this.words.length; i++) {
      let error = 0
      const base = i * 64
      for (let j = 0; j < 64 && error < costs[k - 1]; j++) {
        const delta = this.bank[base + j] - query[j]
        error += delta * delta
      }
      if (error >= costs[k - 1]) continue
      let index = k - 1
      while (index > 0 && error < costs[index - 1]) {
        ids[index] = ids[index - 1]
        costs[index] = costs[index - 1]
        index--
      }
      ids[index] = i
      costs[index] = error
    }
    return Array.from(ids, id => this.words[id])
  }

  rank(xy: Float32Array, logits: Float32Array): string[] {
    const probs = probabilities(logits)
    return this.shortlist(xy)
      .map(word => ({ word, score: ctcScore(word, probs) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, 3).map(candidate => candidate.word)
  }
}
