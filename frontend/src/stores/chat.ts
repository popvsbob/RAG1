/**
 * 聊天会话全局状态（Pinia）：会话列表、当前会话、消息流
 * session_id 持久化到 localStorage（"后端建会话、不做鉴权"的既定方案）
 */
import { computed, ref } from 'vue'
import { defineStore } from 'pinia'
import {
  createSession as apiCreateSession,
  deleteSession as apiDeleteSession,
  getSessionMessages,
  listSessions,
} from '@/api/session'
import type { SessionSummary, Source } from '@/api/types'

const STORAGE_KEY = 'trip_rag.session_id'

/** UI 层消息模型（历史消息与 SSE 流式消息统一） */
export interface UiMessage {
  id: string
  role: 'user' | 'assistant'
  text: string
  sources?: Source[]
  /** 流式中的节点进度文案 */
  statusLabel?: string
  /** 是否正在流式生成 */
  streaming?: boolean
  error?: string
  ts?: number
}

let seq = 0
function genId(): string {
  seq += 1
  return `m-${Date.now()}-${seq}`
}

export const useChatStore = defineStore('chat', () => {
  const sessions = ref<SessionSummary[]>([])
  const currentSessionId = ref<string>(localStorage.getItem(STORAGE_KEY) ?? '')
  const messages = ref<UiMessage[]>([])
  const sessionsLoading = ref(false)
  const historyLoading = ref(false)

  const currentSession = computed<SessionSummary | null>(
    () => sessions.value.find((s) => s.session_id === currentSessionId.value) ?? null,
  )

  function persist(): void {
    if (currentSessionId.value) localStorage.setItem(STORAGE_KEY, currentSessionId.value)
    else localStorage.removeItem(STORAGE_KEY)
  }

  async function refreshSessions(): Promise<void> {
    sessionsLoading.value = true
    try {
      const res = await listSessions()
      sessions.value = res.items
    } finally {
      sessionsLoading.value = false
    }
  }

  /** 加载当前会话的历史消息（后端正序返回） */
  async function loadMessages(): Promise<void> {
    if (!currentSessionId.value) {
      messages.value = []
      return
    }
    historyLoading.value = true
    try {
      const res = await getSessionMessages(currentSessionId.value)
      messages.value = res.items.map((r) => ({
        id: genId(),
        role: r.role === 'user' ? ('user' as const) : ('assistant' as const),
        text: r.text,
        ts: r.ts,
      }))
    } finally {
      historyLoading.value = false
    }
  }

  async function selectSession(sessionId: string): Promise<void> {
    if (currentSessionId.value === sessionId) return
    currentSessionId.value = sessionId
    persist()
    await loadMessages()
  }

  async function createSession(): Promise<string> {
    const res = await apiCreateSession()
    currentSessionId.value = res.session_id
    persist()
    messages.value = []
    await refreshSessions()
    return res.session_id
  }

  async function removeSession(sessionId: string): Promise<void> {
    await apiDeleteSession(sessionId)
    await refreshSessions()
    // 删除的是当前会话：自动切到列表第一个，没有则清空
    if (currentSessionId.value === sessionId) {
      const next = sessions.value[0]?.session_id ?? ''
      currentSessionId.value = next
      persist()
      await loadMessages()
    }
  }

  /** 本地新增一条消息（不落库；历史由后端 n07 写 Mongo） */
  function appendMessage(msg: Omit<UiMessage, 'id'>): UiMessage {
    const item: UiMessage = { ...msg, id: genId() }
    messages.value.push(item)
    // 返回响应式代理，保证 SSE 回调里的修改能触发渲染
    return messages.value[messages.value.length - 1]!
  }

  /** 更新一条消息（SSE 回调用）；传函数可在响应式上下文里一次改多个字段 */
  function updateMessage(id: string, patch: Partial<UiMessage> | ((m: UiMessage) => void)): void {
    const target = messages.value.find((m) => m.id === id)
    if (!target) return
    if (typeof patch === 'function') patch(target)
    else Object.assign(target, patch)
  }

  /** 清空当前会话（如 404 会话不存在时），下次发送自动重建 */
  function clearCurrent(): void {
    currentSessionId.value = ''
    persist()
    messages.value = []
  }

  return {
    sessions,
    currentSessionId,
    currentSession,
    messages,
    sessionsLoading,
    historyLoading,
    refreshSessions,
    loadMessages,
    selectSession,
    createSession,
    removeSession,
    appendMessage,
    updateMessage,
    clearCurrent,
  }
})
