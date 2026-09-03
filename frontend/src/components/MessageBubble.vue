<script setup lang="ts">
/**
 * 消息气泡：
 * - 助手侧 markdown-it 渲染：答案文本内 ![](MinIO URL) 图片语法直接渲染（D10 单层，前端唯一图片来源）
 * - 文末参考来源 [n] 折叠展示（index 与行内 [n] 严格一致，契约 §3.3）
 * - 流式中显示节点进度文案 + 光标动画
 */
import { computed } from 'vue'
import MarkdownIt from 'markdown-it'
import type { UiMessage } from '@/stores/chat'

const props = defineProps<{ message: UiMessage }>()

const md = new MarkdownIt({
  html: false, // 禁止 HTML 注入
  linkify: true,
  breaks: true,
})

const renderedHtml = computed(() => md.render(props.message.text))
const hasSources = computed(() => (props.message.sources?.length ?? 0) > 0)
</script>

<template>
  <div class="bubble-row" :class="message.role">
    <div v-if="message.role === 'user'" class="bubble bubble-user">
      <div class="bubble-text">{{ message.text }}</div>
    </div>
    <div v-else class="bubble bubble-assistant">
      <!-- 流式进度文案（尚无内容时） -->
      <div v-if="message.streaming && !message.text" class="status-line">
        <span class="dot"></span>{{ message.statusLabel || '正在思考…' }}
      </div>
      <!-- Markdown 渲染（含图片、行内 [n] 引用） -->
      <div v-else class="bubble-md" v-html="renderedHtml"></div>
      <!-- 生成中光标 -->
      <span v-if="message.streaming && message.text" class="cursor"></span>
      <!-- 错误提示 -->
      <div v-if="message.error" class="bubble-error">{{ message.error }}</div>
      <!-- 参考来源（index 与答案行内 [n] 严格一致） -->
      <details v-if="hasSources" class="sources">
        <summary>参考来源（{{ message.sources?.length ?? 0 }}）</summary>
        <div v-for="s in message.sources" :key="s.index" class="source-item">
          <span class="source-index">[{{ s.index }}]</span>
          <a v-if="s.url" :href="s.url" target="_blank" rel="noopener noreferrer">{{ s.label }}</a>
          <span v-else>{{ s.label }}</span>
        </div>
      </details>
    </div>
  </div>
</template>

<style scoped>
.bubble-row {
  display: flex;
  margin-bottom: 16px;
}

.bubble-row.user {
  justify-content: flex-end;
}

.bubble-row.assistant {
  justify-content: flex-start;
}

.bubble {
  max-width: 78%;
  border-radius: 12px;
  padding: 10px 14px;
}

.bubble-user {
  background: #409eff;
  color: #fff;
  border-top-right-radius: 4px;
}

.bubble-user .bubble-text {
  white-space: pre-wrap;
  word-break: break-word;
  line-height: 1.6;
}

.bubble-assistant {
  background: #fff;
  border: 1px solid #e4e7ed;
  border-top-left-radius: 4px;
}

/* 流式状态 */
.status-line {
  display: flex;
  align-items: center;
  gap: 8px;
  color: #909399;
  font-size: 13px;
}

.dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #409eff;
  animation: pulse 1s ease-in-out infinite;
}

@keyframes pulse {
  0%,
  100% {
    opacity: 0.3;
    transform: scale(0.8);
  }
  50% {
    opacity: 1;
    transform: scale(1);
  }
}

.cursor {
  display: inline-block;
  width: 2px;
  height: 14px;
  background: #409eff;
  margin-left: 2px;
  vertical-align: text-bottom;
  animation: blink 1s step-start infinite;
}

@keyframes blink {
  50% {
    opacity: 0;
  }
}

.bubble-error {
  margin-top: 6px;
  color: #f56c6c;
  font-size: 13px;
}

/* Markdown 内容（v-html 需 :deep 穿透） */
.bubble-md {
  line-height: 1.7;
  word-break: break-word;
}

.bubble-md :deep(p) {
  margin: 0 0 8px;
}

.bubble-md :deep(p:last-child) {
  margin-bottom: 0;
}

.bubble-md :deep(h1),
.bubble-md :deep(h2),
.bubble-md :deep(h3),
.bubble-md :deep(h4) {
  margin: 12px 0 8px;
  font-size: 15px;
}

.bubble-md :deep(ul),
.bubble-md :deep(ol) {
  margin: 4px 0 8px;
  padding-left: 20px;
}

.bubble-md :deep(code) {
  background: #f5f7fa;
  border: 1px solid #ebeef5;
  border-radius: 4px;
  padding: 1px 4px;
  font-size: 12px;
}

.bubble-md :deep(pre) {
  background: #f5f7fa;
  border-radius: 8px;
  padding: 10px;
  overflow-x: auto;
}

.bubble-md :deep(pre code) {
  background: none;
  border: none;
  padding: 0;
}

.bubble-md :deep(a) {
  color: #409eff;
}

.bubble-md :deep(img) {
  max-width: 100%;
  border-radius: 8px;
  display: block;
  margin: 8px 0;
}

.bubble-md :deep(blockquote) {
  margin: 8px 0;
  padding: 4px 12px;
  border-left: 3px solid #dcdfe6;
  color: #606266;
  background: #fafafa;
}

.bubble-md :deep(table) {
  border-collapse: collapse;
  margin: 8px 0;
}

.bubble-md :deep(th),
.bubble-md :deep(td) {
  border: 1px solid #ebeef5;
  padding: 4px 10px;
  font-size: 13px;
}

/* 参考来源 */
.sources {
  margin-top: 8px;
  border-top: 1px dashed #e4e7ed;
  padding-top: 6px;
  font-size: 12px;
  color: #909399;
}

.sources summary {
  cursor: pointer;
  user-select: none;
  outline: none;
}

.sources summary:hover {
  color: #409eff;
}

.source-item {
  margin-top: 4px;
  line-height: 1.5;
}

.source-index {
  color: #409eff;
  margin-right: 4px;
}

.source-item a {
  color: #409eff;
  text-decoration: none;
  word-break: break-all;
}

.source-item a:hover {
  text-decoration: underline;
}
</style>
