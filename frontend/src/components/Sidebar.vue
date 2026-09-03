<script setup lang="ts">
/**
 * 侧栏主体：新建会话 + 会话历史列表
 * 列表项标题 = 后端聚合的最近一条用户消息前 10 字（空显示"新会话"）
 */
import { onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Delete, Plus } from '@element-plus/icons-vue'
import { useChatStore } from '@/stores/chat'

const store = useChatStore()
const router = useRouter()

onMounted(() => {
  // 首屏拉取会话列表；后端未就绪时静默（进入页面不弹错）
  store.refreshSessions().catch(() => undefined)
})

function handleCreate(): void {
  store
    .createSession()
    .then(() => router.push('/'))
    .catch((err: Error) => ElMessage.error(err.message || '创建会话失败'))
}

function handleSelect(sessionId: string): void {
  store
    .selectSession(sessionId)
    .catch((err: Error) => ElMessage.error(err.message || '加载会话失败'))
}

function handleDelete(sessionId: string, title: string): void {
  ElMessageBox.confirm(`确定删除会话「${title || '新会话'}」？消息记录将一并删除。`, '删除会话', {
    type: 'warning',
    confirmButtonText: '删除',
    cancelButtonText: '取消',
  })
    .then(() => store.removeSession(sessionId))
    .then(() => ElMessage.success('已删除'))
    .catch((err: unknown) => {
      if (err !== 'cancel' && err instanceof Error) ElMessage.error(err.message || '删除失败')
    })
}
</script>

<template>
  <div class="sidebar">
    <div class="sidebar-action">
      <el-button type="primary" :icon="Plus" class="new-btn" @click="handleCreate">新建会话</el-button>
    </div>
    <el-scrollbar class="session-scroll">
      <div
        v-for="item in store.sessions"
        :key="item.session_id"
        class="session-item"
        :class="{ active: item.session_id === store.currentSessionId }"
        @click="handleSelect(item.session_id)"
      >
        <div class="session-info">
          <div class="session-title">{{ item.title || '新会话' }}</div>
          <div class="session-meta">{{ item.message_count }} 条消息</div>
        </div>
        <el-button
          class="session-delete"
          :icon="Delete"
          text
          size="small"
          @click.stop="handleDelete(item.session_id, item.title)"
        />
      </div>
      <div v-if="!store.sessions.length && !store.sessionsLoading" class="session-empty">
        暂无会话，点击上方按钮开始
      </div>
    </el-scrollbar>
  </div>
</template>

<style scoped>
.sidebar {
  display: flex;
  flex-direction: column;
  flex: 1;
  min-height: 0;
}

.sidebar-action {
  padding: 0 12px 8px;
}

.new-btn {
  width: 100%;
}

.session-scroll {
  flex: 1;
  min-height: 0;
}

.session-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin: 2px 8px;
  padding: 8px 10px;
  border-radius: 8px;
  cursor: pointer;
  transition: background 0.2s;
}

.session-item:hover {
  background: #f5f7fa;
}

.session-item.active {
  background: #ecf5ff;
}

.session-info {
  min-width: 0;
  flex: 1;
}

.session-title {
  font-size: 14px;
  color: #303133;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.session-item.active .session-title {
  color: #409eff;
  font-weight: 600;
}

.session-meta {
  margin-top: 2px;
  font-size: 12px;
  color: #909399;
}

.session-delete {
  flex-shrink: 0;
  visibility: hidden;
  color: #909399;
}

.session-item:hover .session-delete {
  visibility: visible;
}

.session-empty {
  padding: 24px 16px;
  text-align: center;
  color: #909399;
  font-size: 13px;
}
</style>
