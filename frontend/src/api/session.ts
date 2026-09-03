/**
 * 会话管理接口（契约 §2 接口 2/3/4/5，全走 axios）
 */
import { http } from './http'
import type { ChatMessageRecord, SessionSummary } from './types'

/** 创建会话（服务端生成 session_id，前端持久化到 localStorage） */
export function createSession(): Promise<{ session_id: string }> {
  return http.post('/sessions')
}

/** 会话列表（updated_ts 倒序；title 为空表示无消息的新会话） */
export function listSessions(limit = 50): Promise<{ items: SessionSummary[] }> {
  return http.get('/sessions', { params: { limit } })
}

/** 会话消息分页（正序返回；before_ts 为向上翻页游标） */
export function getSessionMessages(
  sessionId: string,
  limit = 50,
  beforeTs?: number,
): Promise<{ items: ChatMessageRecord[] }> {
  return http.get(`/sessions/${sessionId}/messages`, {
    params: beforeTs === undefined ? { limit } : { limit, before_ts: beforeTs },
  })
}

/** 删除会话（消息 + 会话文档一并删除） */
export function deleteSession(sessionId: string): Promise<{ deleted: boolean }> {
  return http.delete(`/sessions/${sessionId}`)
}
