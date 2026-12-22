import { InferenceSession, Tensor, env } from 'onnxruntime-web/wasm'
import wasm from '../../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm?url'
import model from '../../results/milestone2/swipenet.onnx?url'
import { Dictionary } from './decoder.ts'

export async function loadEncoder() {
  env.wasm.numThreads = 1
  env.wasm.wasmPaths = { wasm: new URL(wasm, location.href).href }
  const session = await InferenceSession.create(model, { executionProviders: ['wasm'] })
  return async (xy: Float32Array, dictionary: Dictionary) => {
    const input = new Tensor('float32', xy, [1, 64, 2])
    const { logits } = await session.run({ xy: input })
    return dictionary.rank(xy, logits.data as Float32Array)
  }
}
