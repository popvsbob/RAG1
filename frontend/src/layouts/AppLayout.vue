<script setup lang="ts">
/**
 * 应用布局（方案 A，D7）：左侧栏顶部导航【对话】【知识库导入】+ 会话历史主体，右侧 router-view
 */
import { useRoute } from 'vue-router'
import { ChatDotRound, Collection, Location } from '@element-plus/icons-vue'
import Sidebar from '@/components/Sidebar.vue'

const route = useRoute()
</script>

<template>
  <el-container class="app-layout">
    <el-aside width="248px" class="app-aside">
      <div class="brand">
        <el-icon :size="20" class="brand-logo"><Location /></el-icon>
        <span class="brand-name">旅游知识库问答</span>
      </div>
      <nav class="app-nav">
        <router-link to="/" class="nav-item" :class="{ active: route.name === 'chat' }">
          <el-icon><ChatDotRound /></el-icon>
          <span>对话</span>
        </router-link>
        <router-link to="/knowledge" class="nav-item" :class="{ active: route.name === 'knowledge' }">
          <el-icon><Collection /></el-icon>
          <span>知识库导入</span>
        </router-link>
      </nav>
      <div class="aside-divider"></div>
      <Sidebar />
    </el-aside>
    <el-main class="app-main">
      <router-view />
    </el-main>
  </el-container>
</template>

<style scoped>
.app-layout {
  height: 100%;
}

.app-aside {
  display: flex;
  flex-direction: column;
  background: #fff;
  border-right: 1px solid #e4e7ed;
  overflow: hidden;
}

.brand {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 16px 16px 12px;
  font-weight: 600;
  font-size: 15px;
}

.brand-logo {
  color: #409eff;
}

.app-nav {
  display: flex;
  gap: 6px;
  padding: 0 12px;
}

.nav-item {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 8px 0;
  border-radius: 8px;
  text-decoration: none;
  color: #606266;
  font-size: 14px;
  transition: all 0.2s;
}

.nav-item:hover {
  background: #f5f7fa;
  color: #409eff;
}

.nav-item.active {
  background: #ecf5ff;
  color: #409eff;
  font-weight: 600;
}

.aside-divider {
  height: 1px;
  margin: 12px 16px;
  background: #e4e7ed;
}

.app-main {
  padding: 0;
  overflow: hidden;
}
</style>
