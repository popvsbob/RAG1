/**
 * 手写 SSE 流解析（前端规范 §5，已拍板不引第三方库，约 60 行）
 *
 * fetch POST → ReadableStream → 按 '\n\n' 分帧 → 取 'data:' 行 JSON → 回调
 * - 心跳帧 ': ping'（注释帧）直接跳过
 * - AbortController 由调用方传给 fetch，实现"停止生成"（仅断前端流，契约 §3.4）
 */
import type { SseEvent } from './types'

const decoder = new TextDecoder('utf-8')

/** 消费一个 SSE Response，把解析出的事件逐个回调 */
export async function consumeSseStream(
  response: Response,
  onEvent: (event: SseEvent) => void,
): Promise<void> {
  if (!response.body) return
  const reader = response.body.getReader()
  let buffer = ''
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const frames = buffer.split('\n\n')
      buffer = frames.pop() ?? ''
      for (const frame of frames) dispatchFrame(frame, onEvent)
    }
    if (buffer.trim()) dispatchFrame(buffer, onEvent)
  } finally {
    reader.releaseLock()
  }
}

/** 解析单帧：仅处理 data: 行；坏帧静默丢弃（防御性） */
function dispatchFrame(frame: string, onEvent: (event: SseEvent) => void): void {
  const payload = frame
    .split('\n')
    .filter((line) => line.startsWith('data:'))
    .map((line) => line.slice(5).trim())
    .join('\n')
  if (!payload) return
  try {
    onEvent(JSON.parse(payload) as SseEvent)
  } catch {
    // 非 JSON 帧忽略
  }
}
