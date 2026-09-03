<script setup lang="ts">
/**
 * 聊天页：消息流 + 输入框；消费 SSE（status 进度 / token 增量 / done 兜底）
 * 关键约定：反问/纯闲聊没有 token 事件，最终以 done.answer 兜底渲染（契约 §3.3）
 */
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import { ElMessage } from 'element-plus'
import { Promotion, VideoPause } from '@element-plus/icons-vue'
import MessageBubble from '@/components/MessageBubble.vue'
import { streamChat } from '@/api/chat'
import { ApiError } from '@/api/http'
import { queryNodeLabel } from '@/api/nodeLabels'
import { useChatStore } from '@/stores/chat'

const store = useChatStore()

const input = ref('')
const sending = ref(false)
const abortController = ref<AbortController | null>(null)
const scrollRef = ref<HTMLElement | null>(null)

onMounted(() => {
  // 恢复上次会话的历史；后端未就绪时静默
  store.loadMessages().catch(() => undefined)
})

// 消息流自动滚到底部（token 增量、status 变化都会触发）
watch(
  () => store.messages,
  () => {
    void nextTick(() => {
      scrollRef.value?.scrollTo({ top: scrollRef.value.scrollHeight })
    })
  },
  { deep: true },
)

const canSend = computed(() => !sending.value && input.value.trim().length > 0)

async function ensureSession(): Promise<boolean> {
  if (store.currentSessionId) return true
  try {
    await store.createSession()
    return true
  } catch (err) {
    ElMessage.error(err instanceof Error ? err.message : '创建会话失败')
    return false
  }
}

async function handleSend(): Promise<void> {
  const text = input.value.trim()
  if (!text || sending.value) return
  if (!(await ensureSession())) return

  input.value = ''
  store.appendMessage({ role: 'user', text })
  const placeholder = store.appendMessage({
    role: 'assistant',
    text: '',
    streaming: true,
    statusLabel: '正在思考…',
  })

  sending.value = true
  const controller = new AbortController()
  abortController.value = controller

  try {
    await streamChat(
      { session_id: store.currentSessionId, query: text },
      (event) => {
        switch (event.type) {
          case 'status':
            store.updateMessage(placeholder.id, (m) => {
              m.statusLabel = event.stage === 'start' ? queryNodeLabel(event.node) : ''
            })
            break
          case 'token':
            store.updateMessage(placeholder.id, (m) => {
              m.text += event.delta
              m.statusLabel = ''
            })
            break
          case 'done':
            store.updateMessage(placeholder.id, (m) => {
              m.text = event.answer || m.text // 兜底：反问/纯闲聊无 token 事件
              m.sources = event.sources
              m.statusLabel = ''
              m.streaming = false
            })
            break
          case 'error':
            store.updateMessage(placeholder.id, (m) => {
              m.error = event.message
              m.streaming = false
            })
            break
        }
      },
      controller.signal,
    )
    store.updateMessage(placeholder.id, (m) => {
      m.streaming = false
      m.statusLabel = ''
      if (!m.text && !m.error) m.error = '连接中断，请重试'
    })
    await store.refreshSessions().catch(() => undefined)
  } catch (err) {
    const aborted = controller.signal.aborted
    store.updateMessage(placeholder.id, (m) => {
      m.streaming = false
      m.statusLabel = ''
      if (aborted) {
        if (!m.text) m.text = '（已停止生成）'
      } else {
        m.error = err instanceof Error ? err.message : '请求失败'
      }
    })
    // 会话已被服务端删除：清空本地当前会话，下次发送自动重建
    if (!aborted && err instanceof ApiError && err.code === 404) {
      store.clearCurrent()
      await store.refreshSessions().catch(() => undefined)
    } else if (!aborted) {
      await store.refreshSessions().catch(() => undefined)
    }
  } finally {
    sending.value = false
    abortController.value = null
  }
}

/** 停止生成：仅断前端流（AbortController），后端跑完照常入库（契约 §3.4） */
function handleStop(): void {
  abortController.value?.abort()
}

function handleKeydown(e: KeyboardEvent): void {
  if (e.key !== 'Enter' || e.shiftKey) return
  if (e.isComposing) return // 中文输入法组词期间不发送
  e.preventDefault()
  void handleSend()
}

function handleCreate(): void {
  store.createSession().catch((err: Error) => ElMessage.error(err.message || '创建会话失败'))
}
</script>

<template>
  <div class="chat-view">
    <div ref="scrollRef" v-loading="store.historyLoading" class="chat-messages">
      <template v-if="store.messages.length">
        <MessageBubble v-for="msg in store.messages" :key="msg.id" :message="msg" />
      </template>
      <div v-else class="chat-empty">
        <h2>旅游知识库问答</h2>
        <p>基于本地知识库与联网搜索，解答旅行规划、景点、门票、天气等问题</p>
        <el-button v-if="!store.currentSessionId" type="primary" @click="handleCreate">
          新建会话
        </el-button>
        <span v-else class="empty-hint">会话已就绪，直接在下方输入问题</span>
      </div>
    </div>
    <div class="chat-input">
      <el-input
        v-model="input"
        type="textarea"
        :maxlength="2000"
        resize="none"
        :autosize="{ minRows: 2, maxRows: 5 }"
        placeholder="输入你的问题，Enter 发送，Shift+Enter 换行"
        @keydown="handleKeydown"
      />
      <div class="input-actions">
        <span class="input-hint">Enter 发送 · Shift+Enter 换行 · 停止生成仅中断前端展示</span>
        <el-button
          v-if="!sending"
          type="primary"
          :icon="Promotion"
          :disabled="!canSend"
          @click="handleSend"
        >
          发送
        </el-button>
        <el-button v-else type="warning" :icon="VideoPause" @click="handleStop">停止生成</el-button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.chat-view {
  display: flex;
  flex-direction: column;
  height: 100%;
  background: #f5f7fa;
}

.chat-messages {
  flex: 1;
  overflow-y: auto;
  padding: 24px 32px;
}

.chat-empty {
  height: 100%;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  color: #909399;
  text-align: center;
}

.chat-empty h2 {
  color: #303133;
  margin: 0 0 8px;
}

.chat-empty p {
  margin: 0 0 20px;
}

.empty-hint {
  font-size: 13px;
}

.chat-input {
  border-top: 1px solid #e4e7ed;
  background: #fff;
  padding: 12px 32px 14px;
}

.input-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-top: 8px;
}

.input-hint {
  font-size: 12px;
  color: #c0c4cc;
}
</style>
