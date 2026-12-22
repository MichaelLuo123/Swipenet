import { keys, type Sample } from './decoder.ts'

// Interpolate example gestures through the same key centers used for retrieval.
export function example(word: string): Sample[] {
  const anchors = [...word].map(char => keys.get(char)!)
  const result: Sample[] = []
  for (let i = 0; i < anchors.length - 1; i++) {
    const a = anchors[i], b = anchors[i + 1]
    const dx = b[0] - a[0], dy = b[1] - a[1]
    const length = Math.hypot(dx, dy)
    const steps = length ? Math.round(12 + length * 3) : 10
    for (let j = 0; j < steps; j++) {
      const u = j / steps
      const f = u * u * (3 - 2 * u)
      const bow = (i % 2 ? -1 : 1) * 0.32 * Math.sin(Math.PI * u) / (length || 1)
      const x = a[0] + f * dx - dy * bow
      const y = a[1] + f * dy + dx * bow
      result.push({ x: x / 10, y: y / 3, t: result.length * 12 })
    }
  }
  const [x, y] = anchors.at(-1)!
  result.push({ x: x / 10, y: y / 3, t: result.length * 12 })
  return result
}

export function draw(canvas: HTMLCanvasElement, points: Sample[]) {
  const ctx = canvas.getContext('2d')!
  const { clientWidth: w, clientHeight: h } = canvas
  const ratio = devicePixelRatio
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio)
    canvas.height = Math.round(h * ratio)
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
  ctx.clearRect(0, 0, w, h)
  if (!points.length) return
  const first = points[0], last = points.at(-1)!
  const size = Math.min(1, w / 550)
  const path = new Path2D()
  path.moveTo(first.x * w, first.y * h)
  for (let i = 1; i < points.length; i++) {
    const a = points[i-1], b = points[i]
    path.quadraticCurveTo(a.x*w, a.y*h, (a.x+b.x)*w/2, (a.y+b.y)*h/2)
  }
  path.lineTo(last.x * w, last.y * h)
  const gradient = ctx.createLinearGradient(0, h, w, 0)
  gradient.addColorStop(0, '#18bfff')
  gradient.addColorStop(.5, '#2862ff')
  gradient.addColorStop(1, '#7841ff')
  ctx.save()
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
  ctx.strokeStyle = gradient
  ctx.globalAlpha = .15
  ctx.lineWidth = 18 * size
  ctx.stroke(path)
  ctx.globalAlpha = .88
  ctx.lineWidth = 6 * size
  ctx.stroke(path)
  ctx.restore()
  for (const p of [first, last]) {
    ctx.beginPath()
    ctx.arc(p.x*w, p.y*h, (p === last ? 16 : 14) * Math.max(size, .81), 0, 2*Math.PI)
    ctx.fillStyle = p === last ? '#e5edff' : 'white'
    ctx.fill()
    ctx.strokeStyle = gradient
    ctx.lineWidth = (p === last ? 4 : 2.5) * size
    ctx.stroke()
  }
}
