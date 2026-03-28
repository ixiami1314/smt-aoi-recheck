# SMT AOI Recheck 前端设计方案

## 技术栈

| 项 | 选择 |
|---|---|
| 框架 | Vue 3 + Composition API + TypeScript |
| UI 库 | Element Plus |
| HTTP | Axios |
| 路由 | Vue Router 4 |
| 构建 | Vite |
| 项目位置 | `smt-aoi-recheck/frontend/` |
| 部署 | Nginx 独立部署 |

## 页面结构

```
/                        → 重定向到 /dashboard
/dashboard               → 仪表盘
/models                  → 模型列表
/models/:id              → 模型详情（Tab 切换）
  ├── 数据集 Tab
  ├── 分类视图 Tab
  ├── 训练管理 Tab
  ├── 版本管理 Tab
  ├── 推理测试 Tab
  └── 相似度分析 Tab
/system                  → 系统监控
```

## 各页面功能

### 1. 仪表盘 `/dashboard`

- GPU 状态卡片（型号、显存使用率）
- 模型数量、最近训练状态
- 快捷操作入口

### 2. 模型列表 `/models`

- 表格展示：名称、类型、活跃版本、创建时间
- 创建模型对话框（名称 + 类型选择）
- 删除模型（确认弹窗，活跃版本不可删）

### 3. 模型详情 `/models/:id` — 核心页面，Tab 切换

#### 数据集 Tab

- 批次列表下拉框，按批次筛选
- 图片网格浏览，支持 OK/NG 筛选
- 导入图片（输入目录路径，自动识别 _NG_OK / _NG_NG 后缀）
- 图片统计（总数、OK/NG/NA 分布）
- 修改/删除单张图片标签

#### 分类视图 Tab

- 一键批量推理按钮 → 调用 `/api/infer/batch` 对数据集所有图片推理
- 筛选标签页：全部 / 预测OK / 预测NG / 误判
- 图片网格展示：缩略图 + 预测标签 + 置信度 + 真实标签
- 误判图片红色边框高亮
- 底部统计栏：总计、预测OK数、预测NG数、误判数、准确率

#### 训练管理 Tab

- 启动训练：选择批次、配置 epochs/batch_size
- 当前训练进度条（轮询 `/api/train/status`）
- 历史训练任务列表
- 原型训练配置与执行（eps、min_samples、min_cluster_ratio）

#### 版本管理 Tab

- 版本列表（版本号、状态、是否加载、训练指标）
- 操作：加载/卸载/激活
- 查看训练指标详情

#### 推理测试 Tab

- 输入单张图片路径 → 即时推理
- 显示预测结果、置信度、概率分布

#### 相似度分析 Tab

- 特征提取触发按钮
- 选择图片搜索相似图片（top_k 可配置）
- 图片对比展示

### 4. 系统监控 `/system`

- GPU 详细状态（`/api/system/gpu`）
- 已加载模型列表（`/api/infer/status`）
- 服务健康状态（`/api/health`）

## 项目结构

```
frontend/
├── index.html
├── vite.config.ts
├── package.json
├── tsconfig.json
├── src/
│   ├── main.ts
│   ├── App.vue
│   ├── router/index.ts
│   ├── api/
│   │   ├── models.ts
│   │   ├── images.ts
│   │   ├── train.ts
│   │   ├── infer.ts
│   │   ├── versions.ts
│   │   ├── similarity.ts
│   │   └── system.ts
│   ├── views/
│   │   ├── Dashboard.vue
│   │   ├── ModelList.vue
│   │   ├── ModelDetail.vue
│   │   └── SystemMonitor.vue
│   ├── components/
│   │   ├── ImageGrid.vue
│   │   ├── TrainProgress.vue
│   │   └── PredictResult.vue
│   ├── composables/
│   │   └── usePolling.ts
│   └── types/
│       └── index.ts
```

## API 对应关系

| 页面/Tab | API 模块 | 主要端点 |
|---|---|---|
| 仪表盘 | System | GET /api/system/gpu, /api/system/info |
| 模型列表 | Models | GET/POST/DELETE /api/models |
| 数据集 Tab | Images | GET/POST/PATCH/DELETE /api/images |
| 分类视图 Tab | Infer | POST /api/infer/batch |
| 训练管理 Tab | Train + Prototypes | POST /api/train/*, /api/prototypes/* |
| 版本管理 Tab | Versions | GET/POST/DELETE /api/versions |
| 推理测试 Tab | Infer | POST /api/infer/predict |
| 相似度分析 Tab | Similarity | POST /api/similarity/* |
| 系统监控 | System + Health | GET /api/system/*, /api/health |
