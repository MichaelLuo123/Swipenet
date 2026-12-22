export type Selection = { text: string; start: number; end: number }

export function wordEdit(selection: Selection, word: string, shift: boolean) {
  const { text, start, end } = selection
  const left = text.slice(0, start), right = text.slice(end)
  const before = left && !/[\s(]$/.test(left) ? ' ' : ''
  const after = right && !/^[\s.,!?;:)]/.test(right) ? ' ' : ''
  const capitalize = shift || !left.trim() || /[.!?\n]\s*$/.test(left)
  const insertion = capitalize ? word[0].toUpperCase() + word.slice(1) : word
  const from = left.length + before.length
  return {
    text: left + before + insertion + after + right,
    start: from, end: from + insertion.length,
  }
}

export function keyEdit(selection: Selection, key: string): Selection {
  let { start, end, text } = selection
  if (key === 'delete') {
    if (start === end && start) start -= Array.from(text.slice(0, start)).at(-1)!.length
    key = ''
  }
  if (key === 'enter') key = '\n'
  const caret = start + key.length
  return { text: text.slice(0, start) + key + text.slice(end), start: caret, end: caret }
}
