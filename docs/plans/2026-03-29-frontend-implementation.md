# SMT AOI Recheck 前端实现计划

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 为 SMT AOI 复检训练系统构建 Vue 3 前端管理界面，覆盖模型管理、数据集管理、分类视图、训练管理、版本管理、推理测试、相似度分析、系统监控。

**Architecture:** 单页应用，围绕「模型」为核心组织功能。主布局为左侧导航 + 右侧内容区，模型详情页用 Tab 切换六大功能模块。前端通过 Axios 调用后端 FastAPI API，开发环境 Vite 代理到后端 8100 端口。

**Tech Stack:** Vue 3, Composition API, TypeScript, Element Plus, Vue Router 4, Axios, Vite

---

## Task 1: 项目脚手架初始化

**Files:**
- Create: `frontend/` (整个目录)

**Step 1: 用 Vite 创建 Vue 3 + TypeScript 项目**

```bash
cd /Users/junwei/workspace-wujia/smt-aoi-recheck
npm create vite@latest frontend -- --template vue-ts
cd frontend
npm install
```

**Step 2: 安装依赖**

```bash
npm install element-plus @element-plus/icons-vue vue-router@4 axios
```

**Step 3: 配置 Vite 代理（开发环境）**

修改 `frontend/vite.config.ts`:

```ts
import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8100',
        changeOrigin: true,
      },
    },
  },
})
```

**Step 4: 验证项目能启动**

```bash
npm run dev
```

访问 http://localhost:5173 看到 Vite 默认页面即可。

**Step 5: 提交**

```bash
cd /Users/junwei/workspace-wujia/smt-aoi-recheck
git add frontend/
git commit -m "feat: 初始化 Vue 3 前端项目脚手架"
```

---

## Task 2: TypeScript 类型定义 + API 层 + 路由

**Files:**
- Create: `frontend/src/types/index.ts`
- Create: `frontend/src/api/index.ts`
- Create: `frontend/src/api/models.ts`
- Create: `frontend/src/api/images.ts`
- Create: `frontend/src/api/train.ts`
- Create: `frontend/src/api/infer.ts`
- Create: `frontend/src/api/versions.ts`
- Create: `frontend/src/api/similarity.ts`
- Create: `frontend/src/api/system.ts`
- Create: `frontend/src/router/index.ts`

**Step 1: 创建类型定义 `src/types/index.ts`**

```ts
// 模型
export interface Model {
  id: number
  name: string
  type: 'point' | 'part'
  active_version_id: number | null
  created_at: string
}

export interface ModelCreate {
  name: string
  type: 'point' | 'part'
}

// 版本
export interface ModelVersion {
  id: number
  model_id: number
  version: number
  status: 'training' | 'completed' | 'failed'
  file_path: string | null
  metrics: string | null
  is_loaded: boolean
  trained_at: string | null
  created_at: string
}

// 图片
export interface ImageRecord {
  id: number
  model_id: number
  file_path: string
  label: 'OK' | 'NG' | 'NA'
  batch_id: string
  created_at: string
}

export interface ImageImportRequest {
  model_id: number
  batch_id: string
  images: { path: string; label: 'OK' | 'NG' | 'NA' }[]
}

export interface ImageStats {
  total: number
  ok_count: number
  ng_count: number
  na_count: number
}

// 训练
export interface TrainStartRequest {
  model_id: number
  batch_ids: string[]
  epochs?: number
  batch_size?: number
}

export interface TrainTask {
  task_id: string
  model_id: number
  target_version: number
  status: 'pending' | 'running' | 'completed' | 'failed' | 'stopped'
  progress: number
  error_message: string | null
  created_at: string | null
  started_at: string | null
  completed_at: string | null
}

// 推理
export interface PredictRequest {
  model_id: number
  image_path: string
  mode?: 'yolo' | 'prototype'
  ok_threshold?: number
  ng_threshold?: number
}

export interface PredictResult {
  image?: string
  prediction: 'OK' | 'NG'
  confidence: number
  probabilities?: { OK: number; NG: number }
  model_id?: number
  model_name?: string
  version?: number
  inference_time_ms?: number
  total_time_ms?: number
  error?: string
}

export interface BatchPredictResponse {
  total: number
  success: number
  duration_ms: number
  results: PredictResult[]
}

// 相似度
export interface SimilaritySearchResult {
  image: ImageRecord
  similarity: number
}

// 原型
export interface PrototypeTrainRequest {
  model_id: number
  batch_ids: string[]
  params?: {
    eps?: number
    min_samples?: number
    min_cluster_ratio?: number
  }
}

export interface Prototype {
  id: number
  model_id: number
  prototype_type: 'OK' | 'NG'
  cluster_id: number
  sample_count: number
  representative_image_id: number | null
  source_batches: string[]
}

// 系统
export interface GpuInfo {
  name: string
  memory_total: number
  memory_used: number
  memory_free: number
  utilization: number
}

export interface SystemInfo {
  python_version: string
  torch_version: string
  cuda_available: boolean
  gpu_count: number
}
```

**Step 2: 创建 API 基础层 `src/api/index.ts`**

```ts
import axios from 'axios'
import { ElMessage } from 'element-plus'

const api = axios.create({
  baseURL: '/api',
  timeout: 30000,
})

api.interceptors.response.use(
  (res) => res,
  (err) => {
    const msg = err.response?.data?.detail || err.message || '请求失败'
    ElMessage.error(msg)
    return Promise.reject(err)
  }
)

export default api
```

**Step 3: 创建各 API 模块**

`src/api/models.ts`:
```ts
import api from './index'
import type { Model, ModelCreate } from '../types'

export const getModels = () => api.get<Model[]>('/models').then((r) => r.data)

export const getModel = (id: number) => api.get<Model>(`/models/${id}`).then((r) => r.data)

export const createModel = (data: ModelCreate) => api.post<Model>('/models', data).then((r) => r.data)

export const deleteModel = (id: number) => api.delete(`/models/${id}`).then((r) => r.data)
```

`src/api/images.ts`:
```ts
import api from './index'
import type { ImageRecord, ImageImportRequest, ImageStats } from '../types'

export const getImages = (params: {
  model_id?: number
  label?: string
  batch_id?: string
  skip?: number
  limit?: number
}) => api.get<ImageRecord[]>('/images', { params }).then((r) => r.data)

export const getImageStats = (modelId: number) =>
  api.get<ImageStats>(`/images/stats/${modelId}`).then((r) => r.data)

export const getBatches = (modelId: number) =>
  api.get<{ model_id: number; batches: string[] }>(`/images/batches/${modelId}`).then((r) => r.data)

export const importImages = (data: ImageImportRequest) =>
  api.post('/images/import', data).then((r) => r.data)

export const updateImageLabel = (id: number, label: string) =>
  api.patch(`/images/${id}`, { label }).then((r) => r.data)

export const deleteImage = (id: number) =>
  api.delete(`/images/${id}`).then((r) => r.data)
```

`src/api/train.ts`:
```ts
import api from './index'
import type { TrainStartRequest, TrainTask } from '../types'

export const startTraining = (data: TrainStartRequest) =>
  api.post<{ task_id: string; message: string }>('/train/start', data).then((r) => r.data)

export const getTrainStatus = (taskId: string) =>
  api.get<TrainTask>(`/train/status/${taskId}`).then((r) => r.data)

export const stopTraining = (taskId: string) =>
  api.post(`/train/stop/${taskId}`).then((r) => r.data)

export const getTrainTasks = (params?: { model_id?: number; status?: string; limit?: number }) =>
  api.get<TrainTask[]>('/train/tasks', { params }).then((r) => r.data)
```

`src/api/infer.ts`:
```ts
import api from './index'
import type { PredictRequest, PredictResult, BatchPredictResponse } from '../types'

export const predict = (data: PredictRequest) =>
  api.post<PredictResult>('/infer/predict', data).then((r) => r.data)

export const batchPredict = (data: {
  model_id: number
  image_paths: string[]
  mode?: 'yolo' | 'prototype'
}) => api.post<BatchPredictResponse>('/infer/batch', data).then((r) => r.data)

export const getInferStatus = (modelId: number) =>
  api.get(`/infer/status/${modelId}`).then((r) => r.data)
```

`src/api/versions.ts`:
```ts
import api from './index'
import type { ModelVersion } from '../types'

export const getVersions = (modelId: number) =>
  api.get<ModelVersion[]>('/versions', { params: { model_id: modelId } }).then((r) => r.data)

export const getVersion = (versionId: number) =>
  api.get<ModelVersion>(`/versions/${versionId}`).then((r) => r.data)

export const loadVersion = (versionId: number) =>
  api.post(`/versions/${versionId}/load`).then((r) => r.data)

export const activateVersion = (versionId: number) =>
  api.post(`/versions/${versionId}/activate`).then((r) => r.data)

export const unloadVersion = (versionId: number) =>
  api.post(`/versions/${versionId}/unload`).then((r) => r.data)

export const deleteVersion = (versionId: number) =>
  api.delete(`/versions/${versionId}`).then((r) => r.data)
```

`src/api/similarity.ts`:
```ts
import api from './index'

export const extractFeatures = (modelId: number) =>
  api.post('/similarity/extract', { model_id: modelId }).then((r) => r.data)

export const searchSimilar = (imageId: number, topK = 10) =>
  api.post('/similarity/search', { image_id: imageId, top_k: topK }).then((r) => r.data)

export const compareImages = (id1: number, id2: number) =>
  api.post('/similarity/compare', { image_id_1: id1, image_id_2: id2 }).then((r) => r.data)
```

`src/api/system.ts`:
```ts
import api from './index'
import type { GpuInfo, SystemInfo } from '../types'

export const getGpuInfo = () => api.get<GpuInfo>('/system/gpu').then((r) => r.data)

export const getSystemInfo = () => api.get<SystemInfo>('/system/info').then((r) => r.data)

export const getHealth = () => api.get('/health').then((r) => r.data)
```

**Step 4: 创建路由 `src/router/index.ts`**

```ts
import { createRouter, createWebHistory } from 'vue-router'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    {
      path: '/',
      redirect: '/dashboard',
    },
    {
      path: '/dashboard',
      name: 'Dashboard',
      component: () => import('../views/Dashboard.vue'),
    },
    {
      path: '/models',
      name: 'ModelList',
      component: () => import('../views/ModelList.vue'),
    },
    {
      path: '/models/:id',
      name: 'ModelDetail',
      component: () => import('../views/ModelDetail.vue'),
    },
    {
      path: '/system',
      name: 'SystemMonitor',
      component: () => import('../views/SystemMonitor.vue'),
    },
  ],
})

export default router
```

**Step 5: 提交**

```bash
cd /Users/junwei/workspace-wujia/smt-aoi-recheck
git add frontend/src/types/ frontend/src/api/ frontend/src/router/
git commit -m "feat: 添加 TypeScript 类型定义、API 层和路由配置"
```

---

## Task 3: 主布局 + 全局入口

**Files:**
- Modify: `frontend/src/main.ts`
- Modify: `frontend/src/App.vue`
- Create: `frontend/src/App.vue` (主布局)

**Step 1: 配置 main.ts**

```ts
import { createApp } from 'vue'
import ElementPlus from 'element-plus'
import 'element-plus/dist/index.css'
import zhCn from 'element-plus/es/locale/lang/zh-cn'
import * as ElementPlusIconsVue from '@element-plus/icons-vue'
import App from './App.vue'
import router from './router'

const app = createApp(App)

for (const [key, component] of Object.entries(ElementPlusIconsVue)) {
  app.component(key, component)
}

app.use(ElementPlus, { locale: zhCn })
app.use(router)
app.mount('#app')
```

**Step 2: 编写 App.vue 主布局**

左侧导航 + 顶部栏 + 右侧内容区。导航项：仪表盘、模型管理、系统监控。

```vue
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
```

**Step 3: 清理默认文件，创建空白 views 占位**

创建以下空 views（只含 template + script 骨架）：
- `src/views/Dashboard.vue`
- `src/views/ModelList.vue`
- `src/views/ModelDetail.vue`
- `src/views/SystemMonitor.vue`

每个文件基础模板：
```vue
<template>
  <div>页面开发中...</div>
</template>
<script setup lang="ts">
</script>
```

**Step 4: 删除 Vite 默认生成的无用文件**

删除 `src/components/HelloWorld.vue`、`src/assets/vue.svg`、`public/vite.svg`。

**Step 5: 启动验证**

```bash
cd frontend && npm run dev
```

确认左侧导航可点击跳转，页面不报错。

**Step 6: 提交**

```bash
cd /Users/junwei/workspace-wujia/smt-aoi-recheck
git add frontend/
git commit -m "feat: 实现主布局框架和路由导航"
```

---

## Task 4: 仪表盘页面

**Files:**
- Modify: `frontend/src/views/Dashboard.vue`

**Step 1: 实现 Dashboard.vue**

显示：
- GPU 状态卡片（型号、显存使用率、GPU 利用率）
- 模型概览卡片（总数、各模型状态）
- 快捷入口按钮（创建模型、查看系统）

调用 `GET /api/system/gpu`、`GET /api/models`、`GET /api/system/info`。

用 `el-row` + `el-col` 做卡片网格布局，`el-card` 包裹每个信息块。GPU 显存用 `el-progress` 进度条。

**Step 2: 启动验证，确认数据正确展示**

**Step 3: 提交**

```bash
git add frontend/src/views/Dashboard.vue
git commit -m "feat: 实现仪表盘页面"
```

---

## Task 5: 模型列表页面

**Files:**
- Modify: `frontend/src/views/ModelList.vue`

**Step 1: 实现 ModelList.vue**

功能：
- `el-table` 展示模型列表（名称、类型、活跃版本ID、创建时间）
- 顶部「创建模型」按钮 → `el-dialog` 弹出表单（名称输入 + 类型下拉）
- 每行操作列：查看详情（跳转 `/models/:id`）、删除（确认弹窗）
- 页面加载时调用 `GET /api/models`

**Step 2: 验证创建、删除、跳转功能**

**Step 3: 提交**

```bash
git add frontend/src/views/ModelList.vue
git commit -m "feat: 实现模型列表页面"
```

---

## Task 6: 模型详情页面框架 + 数据集 Tab

**Files:**
- Modify: `frontend/src/views/ModelDetail.vue`
- Create: `frontend/src/components/ImageGrid.vue`

**Step 1: 实现 ModelDetail.vue 框架**

- 顶部显示模型名称和基本信息
- `el-tabs` 切换：数据集 / 分类视图 / 训练管理 / 版本管理 / 推理测试 / 相似度分析
- 使用 `<keep-alive>` 缓存 Tab 内容

**Step 2: 实现数据集 Tab**

功能：
- 批次下拉框筛选 + OK/NG 标签筛选
- 统计栏：总数、OK 数、NG 数、NA 数
- 导入按钮 → 弹出对话框（输入目录路径 + 批次ID，自动识别 _NG_OK / _NG_NG 后缀）
- 调用 `GET /api/images` 分页加载，`GET /api/images/stats/{modelId}` 获取统计
- 调用 `GET /api/images/batches/{modelId}` 获取批次列表
- 调用 `POST /api/images/import` 导入图片

**Step 3: 实现 ImageGrid.vue 组件**

图片网格展示组件，props:
- `images`: ImageRecord[]
- 支持点击查看大图（el-image-viewer）
- 每张图下方显示标签，支持右键修改标签或删除

**Step 4: 验证数据集浏览、导入、筛选功能**

**Step 5: 提交**

```bash
git add frontend/src/views/ModelDetail.vue frontend/src/components/ImageGrid.vue
git commit -m "feat: 实现模型详情页框架和数据集管理Tab"
```

---

## Task 7: 分类视图 Tab

**Files:**
- Modify: `frontend/src/views/ModelDetail.vue` (添加分类视图 Tab 内容)

**Step 1: 实现分类视图 Tab**

功能：
- 顶部「一键分类」按钮 → 获取该模型所有图片路径，调用 `POST /api/infer/batch` 批量推理
- 推理完成后，数据存到组件 ref 中
- 筛选标签页：全部(数量) / 预测OK(数量) / 预测NG(数量) / 误判(数量) — 使用 `el-radio-group` 按钮
- 图片网格展示（复用 ImageGrid 组件）：
  - 每张图下方显示：预测标签 + 置信度百分比 + 真实标签
  - 误判图片（预测 != 真实标签）加红色边框 `border: 2px solid #f56c6c`
- 底部统计栏：总计、预测OK数、预测NG数、误判数、准确率百分比

**Step 2: 验证分类功能，确认误判高亮正确**

**Step 3: 提交**

```bash
git add frontend/src/views/ModelDetail.vue
git commit -m "feat: 实现分类视图Tab，支持批量推理和误判高亮"
```

---

## Task 8: 训练管理 Tab

**Files:**
- Modify: `frontend/src/views/ModelDetail.vue` (添加训练管理 Tab)
- Create: `frontend/src/composables/usePolling.ts`

**Step 1: 创建 usePolling 组合式函数**

```ts
// 可复用的轮询 hook，用于训练进度等场景
export function usePolling(fetchFn: () => Promise<void>, intervalMs = 3000) {
  // ...stop/onCleanup logic
}
```

**Step 2: 实现训练管理 Tab**

功能：
- **YOLO 训练区**：
  - 选择批次（el-checkbox-group，从 getBatches 获取）
  - 配置 epochs (el-input-number, 默认50) 和 batch_size (el-input-number, 默认32)
  - 「开始训练」按钮 → 调用 `POST /api/train/start`
  - 进度条：轮询 `GET /api/train/status/{taskId}`，显示 progress 百分比 + 状态文字
  - 「停止训练」按钮 → 调用 `POST /api/train/stop/{taskId}`
- **原型训练区**：
  - 选择批次 + 参数配置（eps、min_samples、min_cluster_ratio）
  - 「开始原型训练」按钮 → 调用 `POST /api/prototypes/train`
- **历史任务列表**：el-table 展示 task_id、版本、状态、创建时间

**Step 3: 验证训练启动、进度轮询、停止功能**

**Step 4: 提交**

```bash
git add frontend/src/views/ModelDetail.vue frontend/src/composables/usePolling.ts
git commit -m "feat: 实现训练管理Tab，支持YOLO训练和原型训练"
```

---

## Task 9: 版本管理 Tab

**Files:**
- Modify: `frontend/src/views/ModelDetail.vue` (添加版本管理 Tab)

**Step 1: 实现版本管理 Tab**

功能：
- `el-table` 展示版本列表：版本号、状态(el-tag)、是否加载(el-tag)、训练时间
- 操作列：加载 / 卸载 / 激活 按钮（根据状态禁用）
  - 已加载 → 显示「卸载」「激活」
  - 未加载 → 显示「加载」
  - 活跃版本 → 标记「当前版本」el-tag success
- 点击行展开查看训练指标（el-descriptions 展示 metrics JSON）
- 删除版本（非活跃版本才可删）

调用 `GET /api/versions?model_id=X`、`POST /api/versions/{id}/load|activate|unload`、`DELETE /api/versions/{id}`。

**Step 2: 验证版本加载、激活、卸载功能**

**Step 3: 提交**

```bash
git add frontend/src/views/ModelDetail.vue
git commit -m "feat: 实现版本管理Tab"
```

---

## Task 10: 推理测试 Tab

**Files:**
- Modify: `frontend/src/views/ModelDetail.vue` (添加推理测试 Tab)
- Create: `frontend/src/components/PredictResult.vue`

**Step 1: 实现 PredictResult.vue 组件**

展示推理结果的卡片组件，props:
- `result`: PredictResult
- 显示预测标签（OK 绿色 / NG 红色）、置信度进度条、概率分布

**Step 2: 实现推理测试 Tab**

功能：
- 输入框：图片路径（el-input）
- 模式选择：YOLO / Prototype（el-radio-group）
- 「推理」按钮 → 调用 `POST /api/infer/predict`
- 结果展示区：使用 PredictResult 组件

**Step 3: 验证单图推理功能**

**Step 4: 提交**

```bash
git add frontend/src/views/ModelDetail.vue frontend/src/components/PredictResult.vue
git commit -m "feat: 实现推理测试Tab"
```

---

## Task 11: 相似度分析 Tab

**Files:**
- Modify: `frontend/src/views/ModelDetail.vue` (添加相似度分析 Tab)

**Step 1: 实现相似度分析 Tab**

功能：
- 「提取特征」按钮 → 调用 `POST /api/similarity/extract`
- 搜索区域：选择图片ID（el-input-number）+ top_k 配置 → 调用 `POST /api/similarity/search`
- 搜索结果：网格展示相似图片，每张下方显示相似度百分比（el-progress）
- 图片对比：选择两张图片 ID → 调用 `POST /api/similarity/compare` → 显示相似度分数

**Step 2: 验证特征提取、搜索、对比功能**

**Step 3: 提交**

```bash
git add frontend/src/views/ModelDetail.vue
git commit -m "feat: 实现相似度分析Tab"
```

---

## Task 12: 系统监控页面

**Files:**
- Modify: `frontend/src/views/SystemMonitor.vue`

**Step 1: 实现 SystemMonitor.vue**

功能：
- GPU 状态卡片：名称、显存（进度条）、GPU 利用率（进度条）
- 已加载模型列表：调用 `GET /api/infer/status/{modelId}` 遍历所有模型
- 服务健康状态：调用 `GET /api/health`

**Step 2: 验证页面展示正确**

**Step 3: 提交**

```bash
git add frontend/src/views/SystemMonitor.vue
git commit -m "feat: 实现系统监控页面"
```

---

## Task 13: 整体验证 + Nginx 部署配置

**Files:**
- Create: `frontend/nginx.conf`

**Step 1: 全流程验证**

启动前端 `npm run dev`，连接后端服务，验证所有页面功能。

**Step 2: 构建生产版本**

```bash
cd frontend && npm run build
```

**Step 3: 创建 Nginx 配置文件**

```nginx
server {
    listen 80;
    server_name _;

    root /usr/share/nginx/html;
    index index.html;

    location / {
        try_files $uri $uri/ /index.html;
    }

    location /api/ {
        proxy_pass http://127.0.0.1:8100;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

**Step 4: 提交**

```bash
git add frontend/
git commit -m "feat: 添加 Nginx 部署配置，完成前端项目"
```
