/**
 * 路由（布局方案 A，D7）：AppLayout 承载左侧栏（导航 + 会话历史），右侧 router-view 切换页面
 */
import { createRouter, createWebHistory } from 'vue-router'
import AppLayout from '@/layouts/AppLayout.vue'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    {
      path: '/',
      component: AppLayout,
      children: [
        { path: '', name: 'chat', component: () => import('@/views/ChatView.vue') },
        { path: 'knowledge', name: 'knowledge', component: () => import('@/views/KnowledgeView.vue') },
      ],
    },
  ],
})

export default router
