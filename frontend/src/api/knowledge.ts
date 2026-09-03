/**
 * 知识库导入接口（契约 §2 接口 7/8、§4 异步任务轮询模型，全走 axios）
 */
import { http } from './http'
import type { TaskInfo } from './types'

/** 上传白名单（与后端导入链路支持的扩展名一致，D13） */
export const UPLOAD_ACCEPT = '.pdf,.md,.docx,.xlsx,.csv'
/** 上传大小上限 50MB（超限后端返回 413） */
export const MAX_UPLOAD_SIZE = 50 * 1024 * 1024

/** 上传文件 → 异步导入，立即返回 task_id */
export function uploadKnowledge(file: File): Promise<{ task_id: string }> {
  const form = new FormData()
  form.append('file', file)
  return http.post('/knowledge/upload', form, { timeout: 120_000 })
}

/** 轮询任务进度（前端 1–2s 一次；404 表示任务不存在或服务重启失效） */
export function getTask(taskId: string): Promise<TaskInfo> {
  return http.get(`/knowledge/tasks/${taskId}`)
}
