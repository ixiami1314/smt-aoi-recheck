<template>
  <el-container class="app-container">
    <el-aside width="200px" class="app-aside">
      <div class="logo">AOI 复检系统</div>
      <el-menu
        :default-active="route.path"
        router
        background-color="#304156"
        text-color="#bfcbd9"
        active-text-color="#409eff"
      >
        <el-menu-item index="/dashboard">
          <el-icon><Monitor /></el-icon>
          <span>仪表盘</span>
        </el-menu-item>
        <el-menu-item index="/models">
          <el-icon><Grid /></el-icon>
          <span>模型管理</span>
        </el-menu-item>
        <el-menu-item index="/system">
          <el-icon><Setting /></el-icon>
          <span>系统监控</span>
        </el-menu-item>
      </el-menu>
    </el-aside>
    <el-container>
      <el-header class="app-header">
        <span class="page-title">{{ currentTitle }}</span>
      </el-header>
      <el-main class="app-main">
        <router-view />
      </el-main>
    </el-container>
  </el-container>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { useRoute } from 'vue-router'

const route = useRoute()

const titleMap: Record<string, string> = {
  '/dashboard': '仪表盘',
  '/models': '模型管理',
  '/system': '系统监控',
}

const currentTitle = computed(() => {
  if (route.path.startsWith('/models/') && route.name === 'ModelDetail') {
    return '模型详情'
  }
  return titleMap[route.path] || 'AOI 复检系统'
})
</script>

<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
html, body, #app { height: 100%; }
.app-container { height: 100vh; }
.app-aside { background: #304156; overflow-y: auto; }
.logo { color: #fff; text-align: center; padding: 20px 0; font-size: 18px; font-weight: bold; border-bottom: 1px solid #3a4a5f; }
.app-header { background: #fff; border-bottom: 1px solid #e6e6e6; display: flex; align-items: center; }
.page-title { font-size: 16px; font-weight: 600; }
.app-main { background: #f5f5f5; padding: 20px; overflow-y: auto; }
</style>
