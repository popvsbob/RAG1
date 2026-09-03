<script setup lang="ts">
/**
 * 知识库导入页：上传 + 任务进度轮询（契约 §4：1–2s 轮询；404 = 任务已失效）
 * 本期范围仅"上传 + 任务反馈"（无文件台账/列表删除，已拍板）
 */
import { onBeforeUnmount, ref } from 'vue'
import { ElMessage } from 'element-plus'
import type { UploadFile, UploadRawFile } from 'element-plus'
import { UploadFilled } from '@element-plus/icons-vue'
import { getTask, MAX_UPLOAD_SIZE, UPLOAD_ACCEPT, uploadKnowledge } from '@/api/knowledge'
import { ApiError } from '@/api/http'
import type { TaskInfo } from '@/api/types'

const tasks = ref<TaskInfo[]>([])
const uploading = ref(false)
let pollTimer: number | null = null

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${bytes} B`
}

function statusText(status: TaskInfo['status']): string {
  switch (status) {
    case 'pending':
      return '排队中'
    case 'running':
      return '处理中'
    case 'success':
      return '成功'
    case 'failed':
      return '失败'
  }
}

function statusTagType(status: TaskInfo['status']): 'info' | 'primary' | 'success' | 'danger' {
  switch (status) {
    case 'pending':
      return 'info'
    case 'running':
      return 'primary'
    case 'success':
      return 'success'
    case 'failed':
      return 'danger'
  }
}

async function handleChange(uploadFile: UploadFile): Promise<void> {
  const raw = uploadFile.raw as UploadRawFile | undefined
  if (!raw) return
  // 客户端预校验：白名单 + 大小（服务端仍会校验）
  const name = raw.name.toLowerCase()
  const ext = `.${name.split('.').pop() ?? ''}`
  if (!UPLOAD_ACCEPT.split(',').includes(ext)) {
    ElMessage.warning(`仅支持 ${UPLOAD_ACCEPT} 格式文件`)
    return
  }
  if (raw.size > MAX_UPLOAD_SIZE) {
    ElMessage.warning('文件大小不能超过 50MB')
    return
  }
  uploading.value = true
  try {
    const { task_id } = await uploadKnowledge(raw)
    const info = await getTask(task_id)
    tasks.value.unshift(info)
    startPolling()
  } catch (err) {
    ElMessage.error(err instanceof Error ? err.message : '上传失败')
  } finally {
    uploading.value = false
  }
}

function startPolling(): void {
  if (pollTimer !== null) return
  pollTimer = window.setInterval(async () => {
    const active = tasks.value.filter((t) => t.status === 'pending' || t.status === 'running')
    for (const task of active) {
      try {
        const info = await getTask(task.task_id)
        Object.assign(task, info)
      } catch (err) {
        if (err instanceof ApiError && err.code === 404) {
          task.status = 'failed'
          task.error = '任务已失效，请重新上传'
        }
        // 其他错误（如后端短暂不可用）保留原状态，下轮重试
      }
    }
    const stillActive = tasks.value.some((t) => t.status === 'pending' || t.status === 'running')
    if (!stillActive) stopPolling()
  }, 1500)
}

function stopPolling(): void {
  if (pollTimer !== null) {
    window.clearInterval(pollTimer)
    pollTimer = null
  }
}

onBeforeUnmount(stopPolling)
</script>

<template>
  <div class="knowledge-view">
    <div class="panel">
      <h3 class="panel-title">知识库导入</h3>
      <p class="panel-desc">
        支持 {{ UPLOAD_ACCEPT }} 格式，单个文件 ≤ 50MB；解析、图片识别、切分、向量化与入库在后台异步执行。
      </p>
      <el-upload
        drag
        action="#"
        :accept="UPLOAD_ACCEPT"
        :auto-upload="false"
        :show-file-list="false"
        :on-change="handleChange"
        :disabled="uploading"
      >
        <el-icon :size="42" class="upload-icon"><UploadFilled /></el-icon>
        <div class="upload-text">将文件拖到此处，或<em>点击上传</em></div>
      </el-upload>
    </div>

    <div v-if="tasks.length" class="panel">
      <h3 class="panel-title">导入任务</h3>
      <div v-for="task in tasks" :key="task.task_id" class="task-item">
        <div class="task-head">
          <span class="task-name">{{ task.file_name }}</span>
          <el-tag :type="statusTagType(task.status)" size="small">{{ statusText(task.status) }}</el-tag>
        </div>
        <div class="task-meta">{{ formatSize(task.file_size) }}</div>
        <el-progress
          v-if="task.status === 'pending' || task.status === 'running'"
          :percentage="Math.min(100, Math.round(task.progress * 100))"
          class="task-progress"
        />
        <div v-if="task.status === 'running' && task.node_label" class="task-node">
          {{ task.node_label }}…
        </div>
        <div v-if="task.status === 'success'" class="task-result success">
          已入库 {{ task.chunks_count }} 个知识块<template v-if="task.destination">
            · 目的地：{{ task.destination }}</template
          >
        </div>
        <div v-if="task.status === 'failed'" class="task-result failed">
          {{ task.error || '导入失败' }}
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.knowledge-view {
  height: 100%;
  overflow-y: auto;
  padding: 24px 32px;
  background: #f5f7fa;
}

.panel {
  background: #fff;
  border: 1px solid #e4e7ed;
  border-radius: 12px;
  padding: 20px 24px;
  margin-bottom: 16px;
}

.panel-title {
  margin: 0 0 6px;
  font-size: 16px;
  color: #303133;
}

.panel-desc {
  margin: 0 0 16px;
  font-size: 13px;
  color: #909399;
}

.upload-icon {
  color: #c0c4cc;
  margin-bottom: 8px;
}

.upload-text {
  color: #606266;
  font-size: 14px;
}

.upload-text em {
  color: #409eff;
  font-style: normal;
}

.task-item {
  padding: 12px 0;
  border-bottom: 1px solid #f0f2f5;
}

.task-item:last-child {
  border-bottom: none;
}

.task-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.task-name {
  font-size: 14px;
  color: #303133;
  word-break: break-all;
}

.task-meta {
  margin-top: 2px;
  font-size: 12px;
  color: #909399;
}

.task-progress {
  margin-top: 8px;
}

.task-node {
  margin-top: 4px;
  font-size: 13px;
  color: #409eff;
}

.task-result {
  margin-top: 6px;
  font-size: 13px;
}

.task-result.success {
  color: #67c23a;
}

.task-result.failed {
  color: #f56c6c;
}
</style>
