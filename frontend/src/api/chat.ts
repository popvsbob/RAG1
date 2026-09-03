/**
 * 对话接口：SSE 流（原生 fetch，唯一不走 axios 的接口，契约 §3）
 */
import { ApiError } from './http'
import { consumeSseStream } from './sse'
import type { SseEvent } from './types'

export interface ChatStreamParams {
  session_id: string
  query: string
}

/** 发起对话并消费 SSE 事件流；signal 用于"停止生成"（仅断前端流，后端照常跑完并入库） */
export async function streamChat(
  params: ChatStreamParams,
  onEvent: (event: SseEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
    signal,
  })
  if (!response.ok) {
    let message = `HTTP ${response.status}`
    try {
      const data = (await response.json()) as { message?: string }
      message = data?.message || message
    } catch {
      // 非 JSON 错误体，保留状态码信息
    }
    throw new ApiError(response.status, message)
  }
  await consumeSseStream(response, onEvent)
}
