<template>
  <div class="model-detail" v-loading="pageLoading">
    <!-- Top: Model info -->
    <el-page-header @back="router.push('/models')" class="page-header">
      <template #content>
        <span class="model-name">{{ model?.name || '加载中...' }}</span>
      </template>
    </el-page-header>

    <el-descriptions :column="3" border class="model-desc" v-if="model">
      <el-descriptions-item label="类型">
        {{ model.type === 'point' ? '点位' : '部件' }}
      </el-descriptions-item>
      <el-descriptions-item label="活跃版本">
        {{ model.active_version_id ?? '无' }}
      </el-descriptions-item>
      <el-descriptions-item label="创建时间">
        {{ model.created_at }}
      </el-descriptions-item>
    </el-descriptions>

    <!-- Tabs -->
    <el-tabs v-model="activeTab" class="main-tabs">
      <el-tab-pane name="dataset">
        <template #label><el-icon style="margin-right: 4px"><Picture /></el-icon>数据集</template>
        <div class="dataset-tab">
          <!-- Stats bar -->
          <div class="stats-bar">
            <el-tag size="large" type="info">
              总数: {{ stats.total }}
            </el-tag>
            <el-tag size="large" type="success">
              OK: {{ stats.ok_count }}
            </el-tag>
            <el-tag size="large" type="danger">
              NG: {{ stats.ng_count }}
            </el-tag>
            <el-tag size="large" type="warning">
              NA: {{ stats.na_count }}
            </el-tag>
          </div>

          <!-- Filter bar -->
          <div class="filter-bar">
            <el-select
              v-model="filterBatch"
              placeholder="选择批次"
              clearable
              style="width: 200px"
              @change="loadImages"
            >
              <el-option
                v-for="b in batches"
                :key="b"
                :label="b"
                :value="b"
              />
            </el-select>
            <el-select
              v-model="filterLabel"
              placeholder="选择标签"
              clearable
              style="width: 120px; margin-left: 12px"
              @change="loadImages"
            >
              <el-option label="全部" value="" />
              <el-option label="OK" value="OK" />
              <el-option label="NG" value="NG" />
              <el-option label="NA" value="NA" />
            </el-select>
            <el-button
              :type="selectMode ? 'warning' : 'default'"
              style="margin-left: 12px"
              @click="toggleSelectMode"
            >
              {{ selectMode ? '退出选择' : '批量选择' }}
            </el-button>
            <el-button
              v-if="selectMode"
              type="info"
              size="default"
              @click="toggleSelectAll"
            >
              {{ isAllSelected ? '取消全选' : '全选本页' }}
            </el-button>
            <el-button
              type="primary"
              style="margin-left: auto"
              @click="showImportDialog = true"
            >
              导入图片
            </el-button>
          </div>

          <!-- Batch action bar -->
          <div class="batch-action-bar" v-if="selectMode && selectedIds.size > 0">
            <span class="batch-info">已选中 {{ selectedIds.size }} 张图片</span>
            <el-popconfirm
              :title="`确定要从数据集中移除选中的 ${selectedIds.size} 张图片吗？`"
              confirm-button-text="确定移除"
              cancel-button-text="取消"
              @confirm="handleBatchDelete"
            >
              <template #reference>
                <el-button type="danger" :loading="batchDeleting">
                  批量移除 ({{ selectedIds.size }})
                </el-button>
              </template>
            </el-popconfirm>
          </div>

          <!-- Image grid -->
          <ImageGrid
            :images="images"
            :loading="imagesLoading"
            :select-mode="selectMode"
            :selected-ids="selectedIds"
            @click-image="openLabelDialog"
            @toggle-select="handleToggleSelect"
          />

          <!-- Pagination -->
          <div class="pagination-bar" v-if="total > 0">
            <el-pagination
              v-model:current-page="currentPage"
              :page-size="pageSize"
              :total="total"
              layout="total, prev, pager, next"
              @current-change="loadImages"
            />
          </div>
        </div>
      </el-tab-pane>

      <el-tab-pane name="classify">
        <template #label><el-icon style="margin-right: 4px"><DataAnalysis /></el-icon>分类视图</template>
        <div class="classify-tab">
          <!-- Top action bar -->
          <div class="classify-action-bar">
            <el-radio-group v-model="classifyMode" size="default" style="margin-right: 16px">
              <el-radio-button value="yolo">YOLO</el-radio-button>
              <el-radio-button value="prototype">Prototype</el-radio-button>
            </el-radio-group>
            <el-button
              type="primary"
              :loading="classifying"
              @click="handleClassify"
            >
              {{ classifying ? '分类中...' : '一键分类' }}
            </el-button>
            <span v-if="classifyProgress" class="classify-progress">{{ classifyProgress }}</span>
          </div>

          <!-- Filter radio group -->
          <div class="classify-filter-bar" v-if="classifyResults.size > 0">
            <el-radio-group v-model="classifyFilter" size="default">
              <el-radio-button value="all">全部({{ classifyStats.total }})</el-radio-button>
              <el-radio-button value="predictOK">预测OK({{ classifyStats.predictOK }})</el-radio-button>
              <el-radio-button value="predictNG">预测NG({{ classifyStats.predictNG }})</el-radio-button>
              <el-radio-button value="misjudged">误判({{ classifyStats.misjudged }})</el-radio-button>
            </el-radio-group>
          </div>

          <!-- Image grid for classify results -->
          <div class="classify-grid" v-if="filteredClassifyResults.length > 0">
            <el-row :gutter="12">
              <el-col :span="4" v-for="item in filteredClassifyResults" :key="item.imageId">
                <el-card
                  class="classify-card"
                  shadow="hover"
                  :class="{ 'misjudged-card': item.isMisjudged }"
                >
                  <div class="image-preview">
                    <img
                      :src="`/api/images/${item.imageId}/file`"
                      :alt="fileName(item.filePath)"
                      loading="lazy"
                      @error="(e: Event) => { const img = e.target as HTMLImageElement; img.style.display = 'none'; const p = img.parentElement; if (p) { p.classList.add('image-error'); p.innerHTML = '<span style=color:#c0c4cc;font-size:12px>加载失败</span>' } }"
                    />
                  </div>
                  <div class="classify-info">
                    <div class="image-filename" :title="fileName(item.filePath)">
                      {{ fileName(item.filePath) }}
                    </div>
                    <div class="classify-tags">
                      <el-tag size="small" type="info" class="label-tag">
                        真实: {{ item.actual }}
                      </el-tag>
                      <el-tag
                        size="small"
                        :type="item.prediction === 'OK' ? 'success' : 'danger'"
                        class="label-tag"
                      >
                        预测: {{ item.prediction }}
                      </el-tag>
                    </div>
                    <div class="classify-confidence">
                      置信度: {{ (item.confidence * 100).toFixed(1) }}%
                    </div>
                  </div>
                </el-card>
              </el-col>
            </el-row>
          </div>

          <el-empty
            v-if="!classifying && classifyResults.size === 0"
            description="点击「一键分类」对数据集进行聚类分类"
          />

          <!-- Bottom statistics bar -->
          <div class="classify-stats-bar" v-if="classifyResults.size > 0">
            <el-tag size="large" type="info">总计: {{ classifyStats.total }}</el-tag>
            <el-tag size="large" type="success">预测OK: {{ classifyStats.predictOK }}</el-tag>
            <el-tag size="large" type="danger">预测NG: {{ classifyStats.predictNG }}</el-tag>
            <el-tag size="large" type="warning">误判: {{ classifyStats.misjudged }}</el-tag>
            <el-tag size="large" :type="classifyStats.accuracy >= 90 ? 'success' : classifyStats.accuracy >= 70 ? 'warning' : 'danger'">
              准确率: {{ classifyStats.accuracy.toFixed(1) }}%
            </el-tag>
          </div>
        </div>
      </el-tab-pane>

      <el-tab-pane name="train">
        <template #label><el-icon style="margin-right: 4px"><TrendCharts /></el-icon>训练管理</template>
        <div class="train-tab">
          <!-- YOLO 训练区 -->
          <el-card class="train-section">
            <template #header>
              <span class="section-title">
                YOLO 训练
                <el-tooltip placement="top" :hide-after="0">
                  <template #content>
                    <div style="max-width: 360px; line-height: 1.6;">
                      <b>训练目的：</b>基于 YOLO 目标检测模型学习区分 OK/NG 样本的特征，适用于样本量充足（建议 ≥ 50 张/类）的场景。<br/><br/>
                      <b>基本方法：</b>使用导入的标注图片作为训练集，通过迁移学习微调预训练 YOLOv8n 模型。训练自动划分训练/验证集，对 NG 样本做数据增强以缓解类别不平衡。训练完成后生成模型版本，可加载用于推理。
                    </div>
                  </template>
                  <el-icon style="margin-left: 6px; color: #909399; cursor: help;"><QuestionFilled /></el-icon>
                </el-tooltip>
              </span>
            </template>

            <!-- 配置表单 -->
            <el-form :inline="false" label-width="120px" class="train-form">
              <el-form-item label="训练批次">
                <el-checkbox-group v-model="yoloForm.batch_ids">
                  <el-checkbox
                    v-for="b in batches"
                    :key="b"
                    :label="b"
                    :value="b"
                  />
                </el-checkbox-group>
              </el-form-item>
              <el-form-item label="Epochs">
                <el-input-number v-model="yoloForm.epochs" :min="1" :max="500" />
              </el-form-item>
              <el-form-item label="Batch Size">
                <el-input-number v-model="yoloForm.batch_size" :min="4" :max="128" :step="4" />
              </el-form-item>
              <el-form-item>
                <el-button
                  type="primary"
                  :loading="yoloStarting"
                  :disabled="yoloForm.batch_ids.length === 0 || !!currentYoloTask"
                  @click="handleStartYoloTraining"
                >
                  {{ yoloStarting ? '启动中...' : '开始训练' }}
                </el-button>
              </el-form-item>
            </el-form>

            <!-- 当前训练进度 -->
            <div v-if="currentYoloTask" class="current-progress">
              <el-divider content-position="left">当前训练进度</el-divider>
              <el-progress
                :percentage="currentYoloTask.progress"
                :status="progressStatus(currentYoloTask.status)"
                :stroke-width="20"
                :text-inside="true"
              />
              <div class="progress-info">
                <span>任务: {{ truncateId(currentYoloTask.task_id) }}</span>
                <span>状态: {{ statusLabel(currentYoloTask.status) }}</span>
                <el-button
                  v-if="currentYoloTask.status === 'running' || currentYoloTask.status === 'pending'"
                  type="danger"
                  size="small"
                  @click="handleStopYoloTraining"
                >
                  停止训练
                </el-button>
              </div>
            </div>

            <!-- 历史任务列表 -->
            <el-divider content-position="left">历史任务</el-divider>
            <el-table :data="yoloTasks" stripe style="width: 100%" v-if="yoloTasks.length > 0">
              <el-table-column prop="task_id" label="任务ID" width="160">
                <template #default="{ row }">
                  <el-tooltip :content="row.task_id" placement="top">
                    <span>{{ truncateId(row.task_id) }}</span>
                  </el-tooltip>
                </template>
              </el-table-column>
              <el-table-column prop="target_version" label="目标版本" width="100" />
              <el-table-column prop="status" label="状态" width="100">
                <template #default="{ row }">
                  <el-tag :type="statusTagType(row.status)" size="small">
                    {{ statusLabel(row.status) }}
                  </el-tag>
                </template>
              </el-table-column>
              <el-table-column prop="progress" label="进度" width="100">
                <template #default="{ row }">
                  {{ row.progress }}%
                </template>
              </el-table-column>
              <el-table-column prop="created_at" label="创建时间">
                <template #default="{ row }">
                  {{ row.created_at || '-' }}
                </template>
              </el-table-column>
            </el-table>
            <el-empty v-else description="暂无训练任务" :image-size="60" />
          </el-card>

          <!-- 原型训练区 -->
          <el-card class="train-section">
            <template #header>
              <span class="section-title">
                原型训练
                <el-tooltip placement="top" :hide-after="0">
                  <template #content>
                    <div style="max-width: 360px; line-height: 1.6;">
                      <b>训练目的：</b>基于特征向量的快速原型匹配方法，无需深度学习训练，适用于样本量较少或需要快速部署的场景。<br/><br/>
                      <b>基本方法：</b>使用 YOLOv8 分类模型的骨干网络提取每张图片的高维特征向量，再通过 DBSCAN 密度聚类将同类特征分组为原型。推理时计算待检图片与各原型的余弦相似度，匹配最接近的原型决定 OK/NG。<br/><br/>
                      <b>参数说明：</b><br/>
                      • <b>eps</b>：聚类半径，越小则分组越细，越大则越宽松（默认 0.3）<br/>
                      • <b>min_samples</b>：最小簇样本数，影响噪声点判定<br/>
                      • <b>min_cluster_ratio</b>：最小簇占比，低于此比例的子簇视为异常
                    </div>
                  </template>
                  <el-icon style="margin-left: 6px; color: #909399; cursor: help;"><QuestionFilled /></el-icon>
                </el-tooltip>
              </span>
            </template>

            <!-- 配置表单 -->
            <el-form :inline="false" label-width="120px" class="train-form">
              <el-form-item label="训练批次">
                <el-checkbox-group v-model="protoForm.batch_ids">
                  <el-checkbox
                    v-for="b in batches"
                    :key="b"
                    :label="b"
                    :value="b"
                  />
                </el-checkbox-group>
              </el-form-item>
              <el-form-item label="eps">
                <el-input-number v-model="protoForm.params.eps" :step="0.05" :precision="2" />
              </el-form-item>
              <el-form-item label="min_samples">
                <el-input-number v-model="protoForm.params.min_samples" :min="1" />
              </el-form-item>
              <el-form-item label="min_cluster_ratio">
                <el-input-number v-model="protoForm.params.min_cluster_ratio" :step="0.01" :precision="2" :min="0" :max="1" />
              </el-form-item>
              <el-form-item>
                <el-button
                  type="primary"
                  :loading="protoStarting"
                  :disabled="protoForm.batch_ids.length === 0"
                  @click="handleStartProtoTraining"
                >
                  {{ protoStarting ? '训练中...' : '开始原型训练' }}
                </el-button>
              </el-form-item>
            </el-form>

            <!-- 原型列表 -->
            <el-divider content-position="left">原型列表</el-divider>
            <el-table :data="prototypes" stripe style="width: 100%" v-if="prototypes.length > 0">
              <el-table-column prop="prototype_type" label="类型" width="80">
                <template #default="{ row }">
                  <el-tag :type="row.prototype_type === 'OK' ? 'success' : 'danger'" size="small">
                    {{ row.prototype_type }}
                  </el-tag>
                </template>
              </el-table-column>
              <el-table-column prop="cluster_id" label="集群ID" width="100" />
              <el-table-column prop="sample_count" label="样本数" width="100" />
              <el-table-column prop="compactness" label="紧密度" width="100">
                <template #default="{ row }">
                  <span v-if="row.compactness != null">{{ row.compactness.toFixed(4) }}</span>
                  <span v-else style="color: #c0c4cc">-</span>
                </template>
              </el-table-column>
              <el-table-column prop="avg_intra_similarity" label="簇内相似度" width="140">
                <template #default="{ row }">
                  <el-progress
                    v-if="row.avg_intra_similarity != null"
                    :percentage="Math.round(row.avg_intra_similarity * 100)"
                    :stroke-width="12"
                    :color="row.avg_intra_similarity >= 0.8 ? '#67C23A' : row.avg_intra_similarity >= 0.5 ? '#E6A23C' : '#F56C6C'"
                  />
                  <span v-else style="color: #c0c4cc">-</span>
                </template>
              </el-table-column>
              <el-table-column prop="source_batches" label="来源批次">
                <template #default="{ row }">
                  {{ (row.source_batches || []).join(', ') }}
                </template>
              </el-table-column>
            </el-table>
            <el-empty v-else description="暂无原型数据，请先训练" :image-size="60" />
          </el-card>
        </div>
      </el-tab-pane>

      <el-tab-pane name="version">
        <template #label><el-icon style="margin-right: 4px"><Files /></el-icon>版本管理</template>
        <div class="version-tab">
          <el-table
            :data="versions"
            stripe
            style="width: 100%"
            v-loading="versionsLoading"
            row-key="id"
          >
            <el-table-column type="expand">
              <template #default="{ row }">
                <div class="expand-content">
                  <!-- Training metrics (excluding distribution) -->
                  <template v-if="row.metrics">
                    <el-descriptions title="训练指标" :column="2" border size="small">
                      <el-descriptions-item
                        v-for="(value, key) in getMetricsWithoutDistribution(row)"
                        :key="key"
                        :label="String(key)"
                      >
                        {{ formatMetricValue(value) }}
                      </el-descriptions-item>
                    </el-descriptions>
                  </template>
                  <div v-else style="color: #909399; font-size: 13px;">暂无训练指标数据</div>

                  <!-- Distribution chart -->
                  <div v-if="getDistributionData(row)" style="margin-top: 16px;">
                    <el-divider content-position="left">特征分布分析</el-divider>
                    <DistributionChart :data="getDistributionData(row)!" />
                  </div>
                  <div v-else-if="row.status === 'completed'" style="margin-top: 12px;">
                    <el-button
                      size="small"
                      type="primary"
                      :loading="distributionAnalyzing === row.id"
                      @click="handleAnalyzeDistribution(row.id)"
                    >
                      {{ distributionAnalyzing === row.id ? '分析中...' : '生成特征分布分析' }}
                    </el-button>
                  </div>
                </div>
              </template>
            </el-table-column>
            <el-table-column prop="version" label="版本号" width="100" />
            <el-table-column prop="status" label="状态" width="120">
              <template #default="{ row }">
                <el-tag :type="versionStatusType(row.status)" size="small">
                  {{ versionStatusLabel(row.status) }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="is_loaded" label="加载状态" width="120">
              <template #default="{ row }">
                <el-tag
                  v-if="model && row.id === model.active_version_id"
                  type="success"
                  size="small"
                  effect="dark"
                >
                  当前版本
                </el-tag>
                <el-tag
                  v-else
                  :type="row.is_loaded ? 'success' : 'info'"
                  size="small"
                >
                  {{ row.is_loaded ? '已加载' : '未加载' }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="trained_at" label="训练时间">
              <template #default="{ row }">
                {{ row.trained_at || '-' }}
              </template>
            </el-table-column>
            <el-table-column label="操作" width="280">
              <template #default="{ row }">
                <div class="version-actions">
                  <!-- Not loaded: show Load button -->
                  <el-button
                    v-if="!row.is_loaded"
                    type="primary"
                    size="small"
                    :loading="versionOperating === row.id"
                    @click="handleLoadVersion(row.id)"
                  >
                    加载
                  </el-button>
                  <!-- Loaded: show Unload and Activate buttons -->
                  <template v-if="row.is_loaded">
                    <el-button
                      size="small"
                      :loading="versionOperating === row.id"
                      @click="handleUnloadVersion(row.id)"
                    >
                      卸载
                    </el-button>
                    <el-button
                      v-if="!(model && row.id === model.active_version_id)"
                      type="success"
                      size="small"
                      :loading="versionActivating === row.id"
                      @click="handleActivateVersion(row.id)"
                    >
                      激活
                    </el-button>
                  </template>
                  <!-- Delete: only for non-active versions -->
                  <el-popconfirm
                    v-if="!(model && row.id === model.active_version_id)"
                    title="确定要删除该版本吗？"
                    confirm-button-text="确定"
                    cancel-button-text="取消"
                    @confirm="handleDeleteVersion(row.id)"
                  >
                    <template #reference>
                      <el-button
                        type="danger"
                        size="small"
                        :loading="versionDeleting === row.id"
                      >
                        删除
                      </el-button>
                    </template>
                  </el-popconfirm>
                </div>
              </template>
            </el-table-column>
          </el-table>

          <el-empty
            v-if="!versionsLoading && versions.length === 0"
            description="暂无版本，请先训练模型"
            :image-size="60"
          />
        </div>
      </el-tab-pane>

      <el-tab-pane name="infer">
        <template #label><el-icon style="margin-right: 4px"><Aim /></el-icon>推理测试</template>
        <div class="infer-tab">
          <el-form :inline="false" label-width="100px" class="infer-form">
            <el-form-item label="图片路径">
              <el-input
                v-model="inferImagePath"
                placeholder="请输入图片路径，例如: /data/resources/batch1/001_OK.jpg"
                clearable
              />
            </el-form-item>
            <el-form-item label="推理模式">
              <el-radio-group v-model="inferMode">
                <el-radio-button value="yolo">YOLO</el-radio-button>
                <el-radio-button value="prototype">Prototype</el-radio-button>
              </el-radio-group>
            </el-form-item>
            <el-form-item>
              <el-button
                type="primary"
                :loading="inferLoading"
                :disabled="!inferImagePath.trim()"
                @click="handlePredict"
              >
                {{ inferLoading ? '推理中...' : '推理' }}
              </el-button>
            </el-form-item>
          </el-form>

          <PredictResultCard
            v-if="inferResult"
            :result="inferResult"
            style="margin-top: 20px;"
          />

          <el-empty
            v-if="!inferLoading && !inferResult"
            description="输入图片路径并点击「推理」按钮进行测试"
            :image-size="60"
          />
        </div>
      </el-tab-pane>

      <el-tab-pane name="similarity">
        <template #label><el-icon style="margin-right: 4px"><Connection /></el-icon>相似度分析</template>
        <div class="similarity-tab">

          <!-- 特征提取区 -->
          <el-card class="similarity-section">
            <template #header>
              <span class="section-title">特征提取</span>
            </template>
            <div class="extract-actions">
              <el-button
                type="primary"
                :loading="extractingFeatures"
                @click="handleExtractFeatures"
              >
                {{ extractingFeatures ? '提取中...' : '提取特征' }}
              </el-button>
            </div>
            <div v-if="extractResult" class="extract-result">
              <el-descriptions :column="2" border size="small">
                <el-descriptions-item
                  v-for="(value, key) in extractResult"
                  :key="String(key)"
                  :label="String(key)"
                >
                  {{ value }}
                </el-descriptions-item>
              </el-descriptions>
            </div>
          </el-card>

          <!-- 相似搜索区 -->
          <el-card class="similarity-section">
            <template #header>
              <span class="section-title">相似搜索</span>
            </template>
            <el-form :inline="true" class="search-form">
              <el-form-item label="图片 ID">
                <el-input-number
                  v-model="searchImageId"
                  :min="1"
                  controls-position="right"
                  placeholder="输入图片ID"
                />
              </el-form-item>
              <el-form-item label="Top K">
                <el-input-number
                  v-model="searchTopK"
                  :min="1"
                  :max="50"
                  controls-position="right"
                />
              </el-form-item>
              <el-form-item>
                <el-button
                  type="primary"
                  :loading="searching"
                  :disabled="!searchImageId"
                  @click="handleSearchSimilar"
                >
                  {{ searching ? '搜索中...' : '搜索' }}
                </el-button>
              </el-form-item>
            </el-form>

            <div v-if="searchResults.length > 0" class="search-results">
              <el-row :gutter="12">
                <el-col :span="6" v-for="item in searchResults" :key="item.image.id">
                  <el-card class="similar-card" shadow="hover">
                    <div class="image-placeholder">
                      <el-icon :size="32" color="#c0c4cc"><Picture /></el-icon>
                    </div>
                    <div class="similar-info">
                      <div class="similar-id">ID: {{ item.image.id }}</div>
                      <div class="similar-filename" :title="fileName(item.image.file_path)">
                        {{ fileName(item.image.file_path) }}
                      </div>
                      <el-progress
                        :percentage="Math.round(item.similarity * 100)"
                        :stroke-width="14"
                        :text-inside="true"
                        :color="similarityColor(item.similarity)"
                      />
                    </div>
                  </el-card>
                </el-col>
              </el-row>
            </div>
            <el-empty
              v-if="!searching && searchResults.length === 0"
              description="输入图片ID并点击「搜索」查找相似图片"
              :image-size="60"
            />
          </el-card>

          <!-- 图片对比区 -->
          <el-card class="similarity-section">
            <template #header>
              <span class="section-title">图片对比</span>
            </template>
            <el-form :inline="true" class="compare-form">
              <el-form-item label="图片1 ID">
                <el-input-number
                  v-model="compareId1"
                  :min="1"
                  controls-position="right"
                />
              </el-form-item>
              <el-form-item label="图片2 ID">
                <el-input-number
                  v-model="compareId2"
                  :min="1"
                  controls-position="right"
                />
              </el-form-item>
              <el-form-item>
                <el-button
                  type="primary"
                  :loading="comparing"
                  :disabled="!compareId1 || !compareId2"
                  @click="handleCompareImages"
                >
                  {{ comparing ? '对比中...' : '对比' }}
                </el-button>
              </el-form-item>
            </el-form>

            <div v-if="compareResult" class="compare-result">
              <el-descriptions :column="3" border size="small">
                <el-descriptions-item label="图片1 ID">
                  {{ compareResult.image_id_1 }}
                </el-descriptions-item>
                <el-descriptions-item label="图片2 ID">
                  {{ compareResult.image_id_2 }}
                </el-descriptions-item>
                <el-descriptions-item label="相似度">
                  <el-tag :type="compareResult.similarity >= 0.8 ? 'success' : compareResult.similarity >= 0.5 ? 'warning' : 'danger'" size="large">
                    {{ (compareResult.similarity * 100).toFixed(2) }}%
                  </el-tag>
                </el-descriptions-item>
              </el-descriptions>
            </div>
          </el-card>

        </div>
      </el-tab-pane>
    </el-tabs>

    <!-- Import dialog -->
    <el-dialog v-model="showImportDialog" title="导入图片" width="560px">
      <el-form :model="importForm" label-width="100px">
        <el-form-item label="批次ID">
          <el-input v-model="importForm.batch_id" placeholder="请输入批次ID" />
        </el-form-item>
        <el-form-item label="导入方式">
          <el-radio-group v-model="importForm.mode">
            <el-radio-button value="directory">目录导入</el-radio-button>
            <el-radio-button value="paths">路径列表</el-radio-button>
          </el-radio-group>
        </el-form-item>
        <template v-if="importForm.mode === 'directory'">
          <el-form-item label="目录路径">
            <el-input
              v-model="importForm.directory"
              placeholder="服务器上的图片目录路径，例如：/data/resources/batch1"
            />
          </el-form-item>
          <el-form-item label="递归扫描">
            <el-switch v-model="importForm.recursive" />
            <span style="margin-left: 8px; color: #909399; font-size: 12px">
              开启后将扫描子目录中的图片
            </span>
          </el-form-item>
          <div style="color: #909399; font-size: 12px; padding: 0 0 0 100px">
            支持 jpg/png/bmp/tif 格式，根据文件名中的 _OK 或 _NG 后缀自动识别标签
          </div>
        </template>
        <template v-else>
          <el-form-item label="图片路径列表">
            <el-input
              v-model="importForm.pathsText"
              type="textarea"
              :rows="8"
              placeholder="每行一个图片路径，例如：&#10;/data/resources/batch1/001_OK.jpg&#10;/data/resources/batch1/002_NG.jpg&#10;&#10;系统将根据文件名中的 _OK 或 _NG 后缀自动识别标签"
            />
          </el-form-item>
        </template>
      </el-form>
      <template #footer>
        <el-button @click="showImportDialog = false">取消</el-button>
        <el-button type="primary" :loading="importing" @click="handleImport">导入</el-button>
      </template>
    </el-dialog>

    <!-- Label edit dialog -->
    <el-dialog v-model="showLabelDialog" title="图片操作" width="360px">
      <div v-if="selectedImage" style="margin-bottom: 12px; color: #909399">
        文件: {{ fileName(selectedImage.file_path) }}
      </div>
      <div style="margin-bottom: 16px;">
        <div style="margin-bottom: 8px; font-size: 14px; color: #606266;">修改标签</div>
        <el-select v-model="newLabel" style="width: 100%">
          <el-option label="OK" value="OK" />
          <el-option label="NG" value="NG" />
          <el-option label="NA" value="NA" />
        </el-select>
      </div>
      <el-divider style="margin: 12px 0;" />
      <div>
        <div style="margin-bottom: 8px; font-size: 14px; color: #606266;">数据集操作</div>
        <el-button
          v-if="!selectedImage?.is_deleted"
          type="danger"
          plain
          :loading="softDeleting"
          @click="handleSoftDelete"
        >
          从数据集中移除
        </el-button>
        <el-button
          v-else
          type="success"
          plain
          :loading="softDeleting"
          @click="handleRestore"
        >
          恢复到数据集
        </el-button>
        <div style="margin-top: 6px; font-size: 12px; color: #909399;">
          移除后训练时将跳过此图片，原文件不会被删除
        </div>
      </div>
      <template #footer>
        <el-button @click="showLabelDialog = false">关闭</el-button>
        <el-button type="primary" :loading="updatingLabel" @click="handleUpdateLabel">保存标签</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, computed, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { Picture, DataAnalysis, TrendCharts, Files, Aim, Connection, QuestionFilled } from '@element-plus/icons-vue'
import ImageGrid from '../components/ImageGrid.vue'
import PredictResultCard from '../components/PredictResult.vue'
import { getImages, getImageStats, getBatches, importImages, importFromDirectory, updateImageLabel, softDeleteImage, restoreImage, batchSoftDelete, classifyDataset } from '../api/images'
import { predict } from '../api/infer'
import { getModel } from '../api/models'
import { startTraining, getTrainStatus, stopTraining, getTrainTasks } from '../api/train'
import { trainPrototypes, getPrototypes } from '../api/prototypes'
import { extractFeatures, searchSimilar, compareImages } from '../api/similarity'
import { getVersions, loadVersion, activateVersion, unloadVersion, deleteVersion, analyzeDistribution } from '../api/versions'
import DistributionChart from '../components/DistributionChart.vue'
import { usePolling } from '../composables/usePolling'
import type { Model, ImageRecord, ImageStats, PredictResult, TrainTask, Prototype, ModelVersion, SimilaritySearchResult } from '../types'

const route = useRoute()
const router = useRouter()
const modelId = Number(route.params.id)

// Model info
const model = ref<Model | null>(null)
const pageLoading = ref(false)

// Active tab
const activeTab = ref('dataset')

// Dataset tab state
const stats = ref<ImageStats>({ total: 0, ok_count: 0, ng_count: 0, na_count: 0 })
const batches = ref<string[]>([])
const images = ref<ImageRecord[]>([])
const imagesLoading = ref(false)

// Filters
const filterBatch = ref('')
const filterLabel = ref('')

// Pagination
const currentPage = ref(1)
const pageSize = 24
const total = ref(0)

// Import dialog
const showImportDialog = ref(false)
const importing = ref(false)
const importForm = ref({
  batch_id: '',
  mode: 'directory' as 'directory' | 'paths',
  directory: '',
  recursive: false,
  pathsText: '',
})

// Label dialog
const showLabelDialog = ref(false)
const selectedImage = ref<ImageRecord | null>(null)
const newLabel = ref('')
const updatingLabel = ref(false)
const softDeleting = ref(false)

// Batch selection
const selectMode = ref(false)
const selectedIds = ref<Set<number>>(new Set())
const batchDeleting = ref(false)

// Load model info
const loadModel = async () => {
  pageLoading.value = true
  try {
    model.value = await getModel(modelId)
  } catch {
    ElMessage.error('获取模型信息失败')
  } finally {
    pageLoading.value = false
  }
}

// Load stats
const loadStats = async () => {
  try {
    stats.value = await getImageStats(modelId)
  } catch {
    ElMessage.error('获取图片统计失败')
  }
}

// Load batches
const loadBatches = async () => {
  try {
    const res = await getBatches(modelId)
    batches.value = res.batches || []
  } catch {
    ElMessage.error('获取批次列表失败')
  }
}

// Load images with current filters and pagination
const loadImages = async () => {
  imagesLoading.value = true
  try {
    const skip = (currentPage.value - 1) * pageSize
    const res = await getImages({
      model_id: modelId,
      label: filterLabel.value || undefined,
      batch_id: filterBatch.value || undefined,
      skip,
      limit: pageSize,
    })
    // API 返回 {total, items} 分页格式
    if (Array.isArray(res)) {
      images.value = res
      total.value = stats.value.total
    } else if (res && typeof res === 'object') {
      images.value = (res as any).items || []
      total.value = (res as any).total ?? stats.value.total
    } else {
      images.value = []
      total.value = 0
    }
  } catch {
    ElMessage.error('获取图片列表失败')
  } finally {
    imagesLoading.value = false
  }
}

// Parse paths from text and detect labels from filename suffix
const parseImportPaths = (text: string): { path: string; label: 'OK' | 'NG' | 'NA' }[] => {
  const lines = text.split('\n').map((l) => l.trim()).filter(Boolean)
  return lines.map((line) => {
    let label: 'OK' | 'NG' | 'NA' = 'NA'
    if (line.includes('_OK.')) {
      label = 'OK'
    } else if (line.includes('_NG.')) {
      label = 'NG'
    }
    return { path: line, label }
  })
}

// Handle import
const handleImport = async () => {
  if (!importForm.value.batch_id.trim()) {
    ElMessage.warning('请输入批次ID')
    return
  }

  importing.value = true
  try {
    if (importForm.value.mode === 'directory') {
      // Directory mode
      if (!importForm.value.directory.trim()) {
        ElMessage.warning('请输入目录路径')
        importing.value = false
        return
      }
      const result = await importFromDirectory({
        model_id: modelId,
        batch_id: importForm.value.batch_id.trim(),
        directory: importForm.value.directory.trim(),
        recursive: importForm.value.recursive,
      })
      ElMessage.success(`扫描 ${result.scanned} 张，成功导入 ${result.imported} 张图片`)
    } else {
      // Paths list mode
      if (!importForm.value.pathsText.trim()) {
        ElMessage.warning('请输入图片路径列表')
        importing.value = false
        return
      }
      const imageData = parseImportPaths(importForm.value.pathsText)
      if (imageData.length === 0) {
        ElMessage.warning('未检测到有效路径')
        importing.value = false
        return
      }
      await importImages({
        model_id: modelId,
        batch_id: importForm.value.batch_id.trim(),
        images: imageData,
      })
      ElMessage.success(`成功导入 ${imageData.length} 张图片`)
    }
    showImportDialog.value = false
    importForm.value = { batch_id: '', mode: 'directory', directory: '', recursive: false, pathsText: '' }
    await Promise.all([loadStats(), loadBatches(), loadImages()])
  } catch {
    ElMessage.error('导入图片失败')
  } finally {
    importing.value = false
  }
}

// Open label edit dialog
const openLabelDialog = (img: ImageRecord) => {
  selectedImage.value = img
  newLabel.value = img.label
  showLabelDialog.value = true
}

// Handle label update
const handleUpdateLabel = async () => {
  if (!selectedImage.value) return
  if (newLabel.value === selectedImage.value.label) {
    showLabelDialog.value = false
    return
  }
  updatingLabel.value = true
  try {
    await updateImageLabel(selectedImage.value.id, newLabel.value)
    ElMessage.success('标签更新成功')
    showLabelDialog.value = false
    await Promise.all([loadStats(), loadImages()])
  } catch {
    ElMessage.error('更新标签失败')
  } finally {
    updatingLabel.value = false
  }
}

// Handle soft delete
const handleSoftDelete = async () => {
  if (!selectedImage.value) return
  softDeleting.value = true
  try {
    await softDeleteImage(selectedImage.value.id)
    ElMessage.success('已从数据集中移除')
    showLabelDialog.value = false
    await Promise.all([loadStats(), loadImages()])
  } catch {
    ElMessage.error('移除失败')
  } finally {
    softDeleting.value = false
  }
}

// Handle restore
const handleRestore = async () => {
  if (!selectedImage.value) return
  softDeleting.value = true
  try {
    await restoreImage(selectedImage.value.id)
    ElMessage.success('已恢复到数据集')
    showLabelDialog.value = false
    await Promise.all([loadStats(), loadImages()])
  } catch {
    ElMessage.error('恢复失败')
  } finally {
    softDeleting.value = false
  }
}

// ========== Batch selection ==========
const isAllSelected = computed(() => {
  return images.value.length > 0 && images.value.every((img) => selectedIds.value.has(img.id))
})

const toggleSelectMode = () => {
  selectMode.value = !selectMode.value
  if (!selectMode.value) {
    selectedIds.value = new Set()
  }
}

const toggleSelectAll = () => {
  if (isAllSelected.value) {
    selectedIds.value = new Set()
  } else {
    const newSet = new Set(selectedIds.value)
    images.value.forEach((img) => newSet.add(img.id))
    selectedIds.value = newSet
  }
}

const handleToggleSelect = (imageId: number) => {
  const newSet = new Set(selectedIds.value)
  if (newSet.has(imageId)) {
    newSet.delete(imageId)
  } else {
    newSet.add(imageId)
  }
  selectedIds.value = newSet
}

const handleBatchDelete = async () => {
  if (selectedIds.value.size === 0) return
  batchDeleting.value = true
  try {
    await batchSoftDelete(Array.from(selectedIds.value))
    ElMessage.success(`已移除 ${selectedIds.value.size} 张图片`)
    selectedIds.value = new Set()
    await Promise.all([loadStats(), loadImages()])
  } catch {
    ElMessage.error('批量移除失败')
  } finally {
    batchDeleting.value = false
  }
}

// Extract filename from path
const fileName = (path: string) => {
  const parts = path.split('/')
  return parts[parts.length - 1] || path
}

// ========== Classify tab state ==========
const classifyMode = ref<'yolo' | 'prototype'>('yolo')
const classifying = ref(false)
const classifyProgress = ref('')
const classifyFilter = ref<'all' | 'predictOK' | 'predictNG' | 'misjudged'>('all')
const classifyResults = ref<Map<number, { prediction: string; confidence: number; actual: string; filePath: string; isMisjudged: boolean }>>(new Map())

// Filtered classify results based on current filter
interface ClassifyItem {
  imageId: number
  filePath: string
  prediction: string
  confidence: number
  actual: string
  isMisjudged: boolean
}

const filteredClassifyResults = computed<ClassifyItem[]>(() => {
  const items: ClassifyItem[] = []
  classifyResults.value.forEach((value, key) => {
    const item: ClassifyItem = {
      imageId: key,
      filePath: value.filePath,
      prediction: value.prediction,
      confidence: value.confidence,
      actual: value.actual,
      isMisjudged: value.isMisjudged,
    }
    if (classifyFilter.value === 'all') {
      items.push(item)
    } else if (classifyFilter.value === 'predictOK' && value.prediction === 'OK') {
      items.push(item)
    } else if (classifyFilter.value === 'predictNG' && value.prediction === 'NG') {
      items.push(item)
    } else if (classifyFilter.value === 'misjudged' && value.isMisjudged) {
      items.push(item)
    }
  })
  return items
})

// Statistics for classify results
const classifyStats = computed(() => {
  let predictOK = 0
  let predictNG = 0
  let misjudged = 0
  classifyResults.value.forEach((value) => {
    if (value.prediction === 'OK') predictOK++
    if (value.prediction === 'NG') predictNG++
    if (value.isMisjudged) misjudged++
  })
  const total = classifyResults.value.size
  const accuracy = total > 0 ? ((total - misjudged) / total) * 100 : 0
  return { total, predictOK, predictNG, misjudged, accuracy }
})

// Handle one-click classify
const handleClassify = async () => {
  classifying.value = true
  classifyProgress.value = '正在提取特征并聚类...'
  classifyResults.value = new Map()
  classifyFilter.value = 'all'

  try {
    classifyProgress.value = '正在提取特征并聚类分类...'
    const result = await classifyDataset(modelId, classifyMode.value, 600000)

    // Store results using image_id as key
    const newResults = new Map<number, { prediction: string; confidence: number; actual: string; filePath: string; isMisjudged: boolean }>()
    for (const r of result.results) {
      newResults.set(r.image_id, {
        prediction: r.prediction,
        confidence: r.confidence,
        actual: r.actual,
        filePath: r.file_path,
        isMisjudged: r.prediction !== r.actual,
      })
    }
    classifyResults.value = newResults
    classifyProgress.value = `分类完成: ${result.success}/${result.total} 张, 准确率 ${result.accuracy.toFixed(1)}%, 耗时 ${(result.duration_ms / 1000).toFixed(1)}s`
    ElMessage.success(`分类完成: 准确率 ${result.accuracy.toFixed(1)}%`)
  } catch {
    ElMessage.error('聚类分类失败')
    classifyProgress.value = '分类失败'
  } finally {
    classifying.value = false
  }
}

// ========== Train tab state ==========
// YOLO training
const yoloForm = ref({
  batch_ids: [] as string[],
  epochs: 50,
  batch_size: 32,
})
const yoloStarting = ref(false)
const currentYoloTask = ref<TrainTask | null>(null)
const yoloTasks = ref<TrainTask[]>([])

// Prototype training
const protoForm = ref({
  batch_ids: [] as string[],
  params: {
    eps: 0.3,
    min_samples: 3,
    min_cluster_ratio: 0.05,
  },
})
const protoStarting = ref(false)
const prototypes = ref<Prototype[]>([])

// Polling for YOLO training status
const pollTrainStatus = async () => {
  if (!currentYoloTask.value) return
  try {
    const task = await getTrainStatus(currentYoloTask.value.task_id)
    currentYoloTask.value = task
    if (task.status === 'completed' || task.status === 'failed' || task.status === 'stopped') {
      yoloPolling.stop()
      await loadYoloTasks()
      if (task.status === 'completed') {
        ElMessage.success('YOLO 训练完成')
      } else if (task.status === 'failed') {
        ElMessage.error('YOLO 训练失败: ' + (task.error_message || '未知错误'))
      }
    }
  } catch {
    yoloPolling.stop()
  }
}
const yoloPolling = usePolling(pollTrainStatus, 3000)

// Start YOLO training
const handleStartYoloTraining = async () => {
  if (yoloForm.value.batch_ids.length === 0) {
    ElMessage.warning('请选择至少一个训练批次')
    return
  }
  yoloStarting.value = true
  try {
    const res = await startTraining({
      model_id: modelId,
      batch_ids: yoloForm.value.batch_ids,
      epochs: yoloForm.value.epochs,
      batch_size: yoloForm.value.batch_size,
    })
    ElMessage.success('训练任务已启动')
    // Start polling
    currentYoloTask.value = {
      task_id: res.task_id,
      model_id: modelId,
      target_version: 0,
      status: 'pending',
      progress: 0,
      error_message: null,
      created_at: new Date().toISOString(),
      started_at: null,
      completed_at: null,
    }
    yoloPolling.start()
    await loadYoloTasks()
  } catch {
    ElMessage.error('启动训练失败')
  } finally {
    yoloStarting.value = false
  }
}

// Stop YOLO training
const handleStopYoloTraining = async () => {
  if (!currentYoloTask.value) return
  try {
    await stopTraining(currentYoloTask.value.task_id)
    ElMessage.success('已发送停止训练请求')
    yoloPolling.stop()
    await loadYoloTasks()
  } catch {
    ElMessage.error('停止训练失败')
  }
}

// Load YOLO training tasks
const loadYoloTasks = async () => {
  try {
    const tasks = await getTrainTasks({ model_id: modelId })
    yoloTasks.value = tasks || []
    // Check if there's a running task
    const runningTask = yoloTasks.value.find(
      (t) => t.status === 'running' || t.status === 'pending'
    )
    if (runningTask) {
      currentYoloTask.value = runningTask
      if (!yoloPolling.polling.value) {
        yoloPolling.start()
      }
    }
  } catch {
    // silently ignore
  }
}

// Start prototype training
const handleStartProtoTraining = async () => {
  if (protoForm.value.batch_ids.length === 0) {
    ElMessage.warning('请选择至少一个训练批次')
    return
  }
  protoStarting.value = true
  try {
    await trainPrototypes({
      model_id: modelId,
      batch_ids: protoForm.value.batch_ids,
      params: {
        eps: protoForm.value.params.eps,
        min_samples: protoForm.value.params.min_samples,
        min_cluster_ratio: protoForm.value.params.min_cluster_ratio,
      },
    })
    ElMessage.success('原型训练完成')
    await loadPrototypes()
  } catch {
    ElMessage.error('原型训练失败')
  } finally {
    protoStarting.value = false
  }
}

// Load prototypes
const loadPrototypes = async () => {
  try {
    const res = await getPrototypes(modelId)
    if (Array.isArray(res)) {
      prototypes.value = res
    } else if (res?.ok_prototypes || res?.ng_prototypes) {
      // Combine ok and ng prototypes into a flat list
      const okList = (res.ok_prototypes || []).map((p: any) => ({ ...p, prototype_type: 'OK' }))
      const ngList = (res.ng_prototypes || []).map((p: any) => ({ ...p, prototype_type: 'NG' }))
      prototypes.value = [...okList, ...ngList]
    } else {
      prototypes.value = res?.prototypes || []
    }
  } catch {
    prototypes.value = []
  }
}

// Helper: truncate task ID
const truncateId = (id: string) => {
  if (!id) return ''
  return id.length > 12 ? id.substring(0, 12) + '...' : id
}

// Helper: status label
const statusLabel = (status: string) => {
  const map: Record<string, string> = {
    pending: '等待中',
    running: '训练中',
    completed: '已完成',
    failed: '失败',
    stopped: '已停止',
  }
  return map[status] || status
}

// Helper: status tag type
const statusTagType = (status: string) => {
  const map: Record<string, string> = {
    pending: 'info',
    running: 'warning',
    completed: 'success',
    failed: 'danger',
    stopped: 'info',
  }
  return map[status] || 'info'
}

// Helper: progress bar status
const progressStatus = (status: string): '' | 'success' | 'warning' | 'exception' => {
  if (status === 'completed') return 'success'
  if (status === 'failed') return 'exception'
  return ''
}

// Watch tab change to load train data
watch(activeTab, (tab) => {
  if (tab === 'train') {
    loadYoloTasks()
    loadPrototypes()
  }
  if (tab === 'version') {
    loadVersionList()
  }
})

// ========== Version management tab state ==========
const versions = ref<ModelVersion[]>([])
const versionsLoading = ref(false)
const versionOperating = ref<number | null>(null)
const versionActivating = ref<number | null>(null)
const versionDeleting = ref<number | null>(null)
const distributionAnalyzing = ref<number | null>(null)

// Helper: handle distribution analysis
const handleAnalyzeDistribution = async (versionId: number) => {
  distributionAnalyzing.value = versionId
  try {
    await analyzeDistribution(versionId)
    ElMessage.success('分布分析完成')
    await loadVersionList()
  } catch {
    ElMessage.error('分布分析失败')
  } finally {
    distributionAnalyzing.value = null
  }
}

const versionStatusType = (status: string) => {
  const map: Record<string, string> = {
    training: 'warning',
    completed: 'success',
    failed: 'danger',
  }
  return map[status] || 'info'
}

const versionStatusLabel = (status: string) => {
  const map: Record<string, string> = {
    training: '训练中',
    completed: '已完成',
    failed: '失败',
  }
  return map[status] || status
}

const parseMetrics = (metrics: string | Record<string, unknown> | null): Record<string, unknown> => {
  if (!metrics) return {}
  if (typeof metrics === 'object') return metrics
  try {
    return JSON.parse(metrics)
  } catch {
    return {}
  }
}

const formatMetricValue = (value: unknown): string => {
  if (typeof value === 'number') {
    return Number.isInteger(value) ? String(value) : value.toFixed(4)
  }
  return String(value)
}

// Get metrics without the distribution key (for display in descriptions)
const getMetricsWithoutDistribution = (version: ModelVersion): Record<string, unknown> => {
  const metrics = parseMetrics(version.metrics)
  const { distribution, ...rest } = metrics
  return rest
}

// Get distribution data from version metrics
const getDistributionData = (version: ModelVersion) => {
  const metrics = parseMetrics(version.metrics)
  const dist = metrics.distribution
  if (dist && typeof dist === 'object') {
    return dist as import('../types').DistributionData
  }
  return null
}

const loadVersionList = async () => {
  versionsLoading.value = true
  try {
    const res = await getVersions(modelId)
    versions.value = Array.isArray(res) ? res : []
  } catch {
    ElMessage.error('获取版本列表失败')
    versions.value = []
  } finally {
    versionsLoading.value = false
  }
}

const handleLoadVersion = async (versionId: number) => {
  versionOperating.value = versionId
  try {
    await loadVersion(versionId)
    ElMessage.success('版本加载成功')
    await Promise.all([loadVersionList(), loadModel()])
  } catch {
    ElMessage.error('加载版本失败')
  } finally {
    versionOperating.value = null
  }
}

const handleUnloadVersion = async (versionId: number) => {
  versionOperating.value = versionId
  try {
    await unloadVersion(versionId)
    ElMessage.success('版本已卸载')
    await Promise.all([loadVersionList(), loadModel()])
  } catch {
    ElMessage.error('卸载版本失败')
  } finally {
    versionOperating.value = null
  }
}

const handleActivateVersion = async (versionId: number) => {
  versionActivating.value = versionId
  try {
    await activateVersion(versionId)
    ElMessage.success('版本已激活')
    await Promise.all([loadVersionList(), loadModel()])
  } catch {
    ElMessage.error('激活版本失败')
  } finally {
    versionActivating.value = null
  }
}

const handleDeleteVersion = async (versionId: number) => {
  versionDeleting.value = versionId
  try {
    await deleteVersion(versionId)
    ElMessage.success('版本已删除')
    await Promise.all([loadVersionList(), loadModel()])
  } catch {
    ElMessage.error('删除版本失败')
  } finally {
    versionDeleting.value = null
  }
}

// ========== Inference test tab state ==========
const inferImagePath = ref('')
const inferMode = ref<'yolo' | 'prototype'>('yolo')
const inferLoading = ref(false)
const inferResult = ref<PredictResult | null>(null)

const handlePredict = async () => {
  if (!inferImagePath.value.trim()) {
    ElMessage.warning('请输入图片路径')
    return
  }
  inferLoading.value = true
  inferResult.value = null
  try {
    const result = await predict({
      model_id: modelId,
      image_path: inferImagePath.value.trim(),
      mode: inferMode.value,
    })
    inferResult.value = result
    if (result.error) {
      ElMessage.warning('推理警告: ' + result.error)
    }
  } catch {
    ElMessage.error('推理失败')
  } finally {
    inferLoading.value = false
  }
}

// ========== Similarity analysis tab state ==========
// Feature extraction
const extractingFeatures = ref(false)
const extractResult = ref<Record<string, unknown> | null>(null)

// Similar search
const searchImageId = ref<number | undefined>(undefined)
const searchTopK = ref(10)
const searching = ref(false)
const searchResults = ref<SimilaritySearchResult[]>([])

// Image comparison
const compareId1 = ref<number | undefined>(undefined)
const compareId2 = ref<number | undefined>(undefined)
const comparing = ref(false)
const compareResult = ref<{ image_id_1: number; image_id_2: number; similarity: number } | null>(null)

// Similarity color helper
const similarityColor = (similarity: number): string => {
  if (similarity >= 0.8) return '#67C23A'
  if (similarity >= 0.6) return '#E6A23C'
  if (similarity >= 0.4) return '#F56C6C'
  return '#909399'
}

// Handle extract features
const handleExtractFeatures = async () => {
  extractingFeatures.value = true
  extractResult.value = null
  try {
    const res = await extractFeatures(modelId)
    extractResult.value = res
    ElMessage.success('特征提取完成')
  } catch {
    ElMessage.error('特征提取失败')
  } finally {
    extractingFeatures.value = false
  }
}

// Handle similar search
const handleSearchSimilar = async () => {
  if (!searchImageId.value) {
    ElMessage.warning('请输入图片ID')
    return
  }
  searching.value = true
  searchResults.value = []
  try {
    const res = await searchSimilar(searchImageId.value, searchTopK.value)
    searchResults.value = Array.isArray(res) ? res : (res?.results || [])
  } catch {
    ElMessage.error('相似搜索失败')
  } finally {
    searching.value = false
  }
}

// Handle image comparison
const handleCompareImages = async () => {
  if (!compareId1.value || !compareId2.value) {
    ElMessage.warning('请输入两个图片ID')
    return
  }
  comparing.value = true
  compareResult.value = null
  try {
    const res = await compareImages(compareId1.value, compareId2.value)
    compareResult.value = res
  } catch {
    ElMessage.error('图片对比失败')
  } finally {
    comparing.value = false
  }
}

// Initialize
onMounted(async () => {
  await loadModel()
  await Promise.all([loadStats(), loadBatches(), loadImages()])
})
</script>

<style scoped>
.model-detail {
  padding: 20px;
}
.page-header {
  margin-bottom: 16px;
}
.model-name {
  font-size: 18px;
  font-weight: 600;
  color: #303133;
}
.model-desc {
  margin-bottom: 20px;
}
.main-tabs {
  margin-top: 8px;
}
.dataset-tab {
  min-height: 300px;
}
.stats-bar {
  display: flex;
  gap: 12px;
  margin-bottom: 16px;
}
.filter-bar {
  display: flex;
  align-items: center;
  margin-bottom: 16px;
}
.pagination-bar {
  display: flex;
  justify-content: center;
  margin-top: 16px;
  padding-bottom: 12px;
}
/* Classify tab styles */
.classify-tab {
  min-height: 300px;
}
.classify-action-bar {
  display: flex;
  align-items: center;
  margin-bottom: 16px;
}
.classify-progress {
  margin-left: 16px;
  color: #909399;
  font-size: 14px;
}
.classify-filter-bar {
  margin-bottom: 16px;
}
.classify-grid {
  margin-top: 12px;
}
.classify-card {
  cursor: default;
  margin-bottom: 12px;
  transition: transform 0.15s;
}
.classify-card:hover {
  transform: translateY(-2px);
}
.classify-card.misjudged-card {
  border: 2px solid #F56C6C;
  box-shadow: 0 0 8px rgba(245, 108, 108, 0.2);
}
.image-preview {
  height: 100px;
  background: #f5f7fa;
  border-radius: 4px;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: center;
}
.image-preview img {
  width: 100%;
  height: 100%;
  object-fit: cover;
}
.image-preview.image-error {
  background: #fef0f0;
}
.classify-info {
  margin-top: 8px;
  text-align: center;
}
.classify-tags {
  display: flex;
  justify-content: center;
  gap: 4px;
  margin-bottom: 4px;
  flex-wrap: wrap;
}
.classify-confidence {
  font-size: 12px;
  color: #909399;
  margin-top: 2px;
}
.classify-stats-bar {
  display: flex;
  gap: 12px;
  margin-top: 20px;
  padding-top: 16px;
  border-top: 1px solid #ebeef5;
}
/* Train tab styles */
.train-tab {
  display: flex;
  flex-direction: column;
  gap: 20px;
  min-height: 300px;
}
.train-section .section-title {
  font-size: 16px;
  font-weight: 600;
  color: #303133;
}
.train-form {
  max-width: 600px;
}
.current-progress {
  margin-top: 12px;
}
.progress-info {
  display: flex;
  align-items: center;
  gap: 16px;
  margin-top: 12px;
  font-size: 14px;
  color: #909399;
}
/* Version tab styles */
.version-tab {
  min-height: 300px;
}
.expand-content {
  padding: 12px 20px;
}
.version-actions {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
/* Infer tab styles */
.infer-tab {
  min-height: 300px;
}
.infer-form {
  max-width: 600px;
}
/* Similarity tab styles */
.similarity-tab {
  display: flex;
  flex-direction: column;
  gap: 20px;
  min-height: 300px;
}
.similarity-section .section-title {
  font-size: 16px;
  font-weight: 600;
  color: #303133;
}
.extract-actions {
  margin-bottom: 12px;
}
.extract-result {
  margin-top: 12px;
}
.search-form,
.compare-form {
  margin-bottom: 12px;
}
.search-results {
  margin-top: 16px;
}
.similar-card {
  margin-bottom: 12px;
  cursor: default;
  transition: transform 0.15s;
}
.similar-card:hover {
  transform: translateY(-2px);
}
.similar-info {
  margin-top: 8px;
  text-align: center;
}
.similar-id {
  font-size: 13px;
  color: #909399;
  margin-bottom: 4px;
}
.similar-filename {
  font-size: 12px;
  color: #909399;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  margin-bottom: 8px;
}
.compare-result {
  margin-top: 16px;
}
/* Batch selection styles */
.batch-action-bar {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 10px 16px;
  margin-bottom: 12px;
  background: #ecf5ff;
  border: 1px solid #d9ecff;
  border-radius: 6px;
}
.batch-info {
  font-size: 14px;
  color: #409EFF;
  font-weight: 500;
}
</style>
