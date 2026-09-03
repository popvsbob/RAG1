/**
 * 前后端通信类型定义（与 md/AGENTS_integration.md 契约一一对应）
 */

// ==================== SSE 事件（§3.2 envelope） ====================

/** status：节点进入/退出 */
export interface StatusEvent {
  type: 'status'
  node: string
  stage: 'start' | 'end'
}

/** token：n07 流式增量文本（仅 qa/planning/闲聊联网有） */
export interface TokenEvent {
  type: 'token'
  delta: string
}

/** done：图正常结束；answer 为全文兜底（反问/纯闲聊无 token 事件）；无 images 字段（D10 单层） */
export interface DoneEvent {
  type: 'done'
  session_id: string
  message_id: string
  intent: string
  params: Record<string, unknown>
  answer: string
  sources: Source[]
}

/** error：图执行异常 */
export interface ErrorEvent {
  type: 'error'
  message: string
}

export type SseEvent = StatusEvent | TokenEvent | DoneEvent | ErrorEvent

// ==================== 引用来源（§3.3） ====================

/** index 与答案行内 [n] 严格一致；本地来源 url 为 null，web 为链接 */
export interface Source {
  index: number
  kind: 'local' | 'web'
  label: string
  url: string | null
}

// ==================== 会话与消息（接口 2/3/4） ====================

export interface SessionSummary {
  session_id: string
  title: string
  message_count: number
  last_active_ts: number
}

export interface ChatMessageRecord {
  role: string
  text: string
  rewritten_query: string
  destinations: string[]
  intent: string
  ts: number
}

// ==================== 导入任务（§5 TaskInfo） ====================

export type TaskStatus = 'pending' | 'running' | 'success' | 'failed'

export interface TaskInfo {
  task_id: string
  file_name: string
  file_size: number
  status: TaskStatus
  current_node: string
  node_label: string
  progress: number
  chunks_count: number
  destination: string
  error: string
  created_ts: number
  updated_ts: number
}
