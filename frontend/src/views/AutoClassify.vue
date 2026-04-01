<template>
  <div class="auto-classify-page">
    <!-- Section 1: Input -->
    <el-card class="input-card" shadow="hover">
      <template #header>
        <div style="display: flex; align-items: center; justify-content: space-between;">
          <div style="display: flex; align-items: center; gap: 8px;">
            <el-icon style="color: #1b2a4a;"><FolderOpened /></el-icon>
            <span class="card-title">AI 自动分类</span>
          </div>
          <!-- History selector -->
          <div v-if="historyList.length > 0" style="display: flex; align-items: center; gap: 8px;">
            <span style="font-size: 13px; color: #909399;">历史记录:</span>
            <el-select
              v-model="selectedHistoryId"
              placeholder="选择历史记录"
              size="small"
              style="width: 320px"
              clearable
              @change="handleHistorySelect"
            >
              <el-option
                v-for="h in historyList"
                :key="h.task_id"
                :label="`${h.directory.split('/').pop()} (${h.total_images}张, ${h.total_categories}类${h.status === 'confirmed' ? ', 已确认' : ''})`"
                :value="h.task_id"
              />
            </el-select>
          </div>
        </div>
      </template>
      <div class="input-row">
        <el-input
          v-model="directory"
          placeholder="输入服务器上的图片目录路径，例如: /data/resources/2026-03-30/avi-test-001"
          clearable
          style="flex: 1"
          @keyup.enter="handleAnalyze"
        />
        <el-checkbox v-model="recursive" style="margin-left: 12px;">递归扫描</el-checkbox>
        <el-button
          type="primary"
          :loading="analyzing"
          :disabled="!directory.trim()"
          @click="handleAnalyze"
        >
          {{ analyzing ? '分析中...' : '开始分析' }}
        </el-button>
      </div>
      <div v-if="analyzing" class="analyze-progress">
        <el-progress :percentage="100" :indeterminate="true" :stroke-width="16" />
        <span style="color: #909399; font-size: 13px;">正在提取特征并聚类分析，请稍候...</span>
      </div>
    </el-card>

    <!-- Section 2: Results -->
    <template v-if="result">
      <!-- Summary bar -->
      <div class="summary-bar">
        <el-tag size="large" type="info">图片总数: {{ result.total_images }}</el-tag>
        <el-tag size="large" type="success">发现大类: {{ result.total_categories }}</el-tag>
        <el-tag size="large" type="warning">耗时: {{ (result.duration_ms / 1000).toFixed(1) }}s</el-tag>
      </div>

      <el-row :gutter="16">
        <!-- Left: Category cards -->
        <el-col :span="8">
          <div class="category-list">
            <div
              v-for="cat in result.categories"
              :key="cat.id"
              class="category-card"
              :class="{ active: selectedCategory === cat.id }"
              @click="selectedCategory = cat.id"
            >
              <div class="cat-header">
                <el-input
                  v-model="cat.name"
                  size="small"
                  class="cat-name-input"
                  @click.stop
                />
                <el-select v-model="categoryTypes[cat.id]" size="small" style="width: 90px" @click.stop>
                  <el-option label="点位" value="point" />
                  <el-option label="部件" value="part" />
                </el-select>
              </div>
              <div class="cat-stats">
                <el-tag size="small">样本: {{ cat.sample_count }}</el-tag>
                <el-tag size="small" type="success">OK: {{ cat.ok_count }}</el-tag>
                <el-tag size="small" type="danger">NG: {{ cat.ng_count }}</el-tag>
              </div>
              <div class="cat-metrics">
                <span>紧密度: {{ cat.compactness.toFixed(4) }}</span>
                <span>相似度: {{ cat.avg_intra_similarity.toFixed(4) }}</span>
              </div>
              <!-- Representative images -->
              <div class="cat-reps" v-if="cat.representative_images && cat.representative_images.length">
                <div class="rep-thumb" v-for="(imgPath, idx) in cat.representative_images.slice(0, 5)" :key="idx">
                  <img :src="toImageUrl(imgPath)" alt="" />
                </div>
              </div>
            </div>
          </div>
        </el-col>

        <!-- Right: t-SNE chart -->
        <el-col :span="16">
          <el-card shadow="hover" class="chart-card">
            <v-chart :option="chartOption" autoresize style="height: 420px; width: 100%" />
          </el-card>
        </el-col>
      </el-row>

      <!-- Section 3: Image review -->
      <el-card class="review-card" shadow="hover">
        <template #header>
          <div style="display: flex; align-items: center; justify-content: space-between;">
            <span class="card-title">图片审核</span>
            <div class="review-filters">
              <el-radio-group v-model="reviewLabel" size="small">
                <el-radio-button value="all">全部</el-radio-button>
                <el-radio-button value="OK">OK</el-radio-button>
                <el-radio-button value="NG">NG</el-radio-button>
              </el-radio-group>
            </div>
          </div>
        </template>

        <!-- Category tabs -->
        <el-tabs v-model="selectedCategory" type="border-card">
          <el-tab-pane
            v-for="cat in result.categories"
            :key="cat.id"
            :label="`${cat.name} (${cat.sample_count})`"
            :name="cat.id"
          >
            <div class="image-grid" v-if="filteredImages.length > 0">
              <el-row :gutter="10">
                <el-col :span="3" v-for="img in filteredImages" :key="img.path">
                  <el-card
                    class="image-card"
                    shadow="hover"
                    :class="{ 'ng-card': img.label === 'NG' }"
                    @click="toggleLabel(img)"
                  >
                    <div class="image-placeholder">
                      <img :src="toImageUrl(img.path)" alt="" class="thumb-img" />
                    </div>
                    <div class="image-info">
                      <div class="image-filename" :title="img.filename">{{ img.filename }}</div>
                      <div class="image-tags">
                        <el-tag
                          size="small"
                          :type="img.label === 'OK' ? 'success' : 'danger'"
                          class="label-tag"
                        >
                          {{ img.label }}
                        </el-tag>
                        <span class="confidence-text">{{ (img.confidence * 100).toFixed(0) }}%</span>
                      </div>
                    </div>
                  </el-card>
                </el-col>
              </el-row>
            </div>
            <el-empty v-else description="没有匹配的图片" :image-size="60" />
          </el-tab-pane>
        </el-tabs>
      </el-card>

      <!-- Bottom action bar -->
      <div class="action-bar">
        <el-button @click="handleDeleteHistory" type="danger" plain size="small">删除历史</el-button>
        <el-button @click="handleRefresh" :loading="analyzing" size="small">刷新重建</el-button>
        <div style="flex: 1" />
        <el-button @click="result = null">丢弃结果</el-button>
        <el-button type="primary" size="large" :loading="confirming" @click="handleConfirm">
          {{ confirming ? '创建中...' : '确认并创建模型' }}
        </el-button>
      </div>
    </template>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { FolderOpened } from '@element-plus/icons-vue'
import { analyzeDirectory, confirmClassification, relabelImages, getHistory, getHistoryTask, deleteHistoryTask } from '../api/autoClassify'
import type { AutoClassifyResult, AutoClassifyImage } from '../types'

// Convert server path to nginx-accessible URL
const toImageUrl = (serverPath: string) => {
  // /data/resources/xxx → /resources/xxx
  return serverPath.replace(/^\/data/, '')
}

const router = useRouter()

// Input state
const directory = ref('')
const recursive = ref(false)
const analyzing = ref(false)
const result = ref<AutoClassifyResult | null>(null)
const selectedCategory = ref<number>(0)
const reviewLabel = ref<'all' | 'OK' | 'NG'>('all')
const confirming = ref(false)

// Category type overrides
const categoryTypes = ref<Record<number, string>>({})

// History state
interface HistoryItem {
  task_id: string
  directory: string
  recursive: boolean
  total_images: number
  total_categories: number
  duration_ms: number
  status: string
  created_at: string | null
  updated_at: string | null
}
const historyList = ref<HistoryItem[]>([])
const selectedHistoryId = ref<string | null>(null)

// Load history on mount
onMounted(async () => {
  try {
    historyList.value = await getHistory()
  } catch { /* ignore */ }
})

// Handle history selection
const handleHistorySelect = async (taskId: string | null) => {
  if (!taskId) return
  try {
    const res = await getHistoryTask(taskId)
    loadResult(res)
  } catch (err: any) {
    ElMessage.error('加载历史记录失败')
  }
}

// Load result into view
const loadResult = (res: AutoClassifyResult) => {
  result.value = res
  selectedCategory.value = res.categories[0]?.id ?? 0
  for (const cat of res.categories) {
    categoryTypes.value[cat.id] = 'point'
  }
}

// Filtered images for current category + label
const filteredImages = computed<AutoClassifyImage[]>(() => {
  if (!result.value) return []
  let imgs = result.value.images.filter(i => i.category_id === selectedCategory.value)
  if (reviewLabel.value !== 'all') {
    imgs = imgs.filter(i => i.label === reviewLabel.value)
  }
  return imgs.slice(0, 200) // limit display
})

// t-SNE chart colors
const CATEGORY_COLORS = [
  '#409EFF', '#67C23A', '#E6A23C', '#F56C6C', '#909399',
  '#1abc9c', '#9b59b6', '#e74c3c', '#3498db', '#f39c12',
  '#2ecc71', '#e67e22', '#34495e', '#16a085', '#c0392b',
]

const chartOption = computed(() => {
  if (!result.value) return {}

  const okPoints: Record<number, number[][]> = {}
  const ngPoints: Record<number, number[][]> = {}

  for (let i = 0; i < result.value.tsne_x.length; i++) {
    const catId = result.value.tsne_categories[i]
    const label = result.value.tsne_labels[i]
    const point = [result.value.tsne_x[i], result.value.tsne_y[i]]
    if (label === 'NG') {
      if (!ngPoints[catId]) ngPoints[catId] = []
      ngPoints[catId].push(point)
    } else {
      if (!okPoints[catId]) okPoints[catId] = []
      okPoints[catId].push(point)
    }
  }

  const series: any[] = []
  const allCatIds = [...new Set(result.value.tsne_categories)]

  for (const catId of allCatIds) {
    const color = CATEGORY_COLORS[catId % CATEGORY_COLORS.length]
    if (okPoints[catId]?.length) {
      series.push({
        name: `Cat-${catId + 1} OK`,
        type: 'scatter',
        data: okPoints[catId],
        itemStyle: { color, opacity: 0.5 },
        symbolSize: 5,
      })
    }
    if (ngPoints[catId]?.length) {
      series.push({
        name: `Cat-${catId + 1} NG`,
        type: 'scatter',
        data: ngPoints[catId],
        itemStyle: { color: '#F56C6C', borderColor: color, borderWidth: 2, opacity: 0.9 },
        symbolSize: 10,
      })
    }
  }

  return {
    title: { text: 't-SNE 特征分布', left: 'center', textStyle: { color: '#303133', fontSize: 14 } },
    tooltip: {
      trigger: 'item',
      formatter: (p: any) => `${p.seriesName}<br/>x: ${p.data[0].toFixed(2)}<br/>y: ${p.data[1].toFixed(2)}`,
    },
    legend: { type: 'scroll', top: 30, textStyle: { color: '#606266', fontSize: 11 } },
    grid: { top: 60, left: 60, right: 30, bottom: 50 },
    xAxis: { type: 'value', name: 't-SNE 1', splitLine: { lineStyle: { color: '#ebeef5' } } },
    yAxis: { type: 'value', name: 't-SNE 2', splitLine: { lineStyle: { color: '#ebeef5' } } },
    dataZoom: [{ type: 'inside' }, { type: 'slider', height: 20, bottom: 5 }],
    series,
  }
})

// Handle analyze
const handleAnalyze = async () => {
  if (!directory.value.trim()) return
  analyzing.value = true
  result.value = null
  selectedHistoryId.value = null
  try {
    const res = await analyzeDirectory({
      directory: directory.value.trim(),
      recursive: recursive.value,
    }, 600000)
    loadResult(res)
    ElMessage.success(`分析完成: ${res.total_images} 张图片, ${res.total_categories} 个大类`)
    // Refresh history list
    historyList.value = await getHistory()
    selectedHistoryId.value = res.task_id
  } catch (err: any) {
    const msg = err?.response?.data?.detail || err?.message || '分析失败'
    ElMessage.error(msg)
  } finally {
    analyzing.value = false
  }
}

// Toggle OK/NG label
const toggleLabel = async (img: AutoClassifyImage) => {
  if (!result.value) return
  const newLabel = img.label === 'OK' ? 'NG' : 'OK'
  try {
    await relabelImages({
      task_id: result.value.task_id,
      images: [{ path: img.path, category_id: img.category_id, label: newLabel }],
    })
    img.label = newLabel
    // Update category stats
    const cat = result.value.categories.find(c => c.id === img.category_id)
    if (cat) {
      if (newLabel === 'OK') { cat.ok_count++; cat.ng_count-- }
      else { cat.ng_count++; cat.ok_count-- }
    }
    result.value.tsne_labels = result.value.images.map(i => i.label)
  } catch {
    ElMessage.error('修改标签失败')
  }
}

// Confirm and create models
const handleConfirm = async () => {
  if (!result.value) return
  try {
    await ElMessageBox.confirm(
      `将创建 ${result.value.total_categories} 个模型并导入 ${result.value.total_images} 张图片，确认？`,
      '确认分类',
      { confirmButtonText: '确认', cancelButtonText: '取消', type: 'info' }
    )
  } catch {
    return
  }

  confirming.value = true
  try {
    const res = await confirmClassification({
      task_id: result.value.task_id,
      categories: result.value.categories.map(cat => ({
        id: cat.id,
        name: cat.name,
        type: categoryTypes.value[cat.id] || 'point',
      })),
    })
    ElMessage.success(`成功创建 ${res.created_models.length} 个模型，导入 ${res.total_imported} 张图片`)
    result.value = null
    selectedHistoryId.value = null
    // Refresh history list
    historyList.value = await getHistory()
    router.push('/models')
  } catch (err: any) {
    const msg = err?.response?.data?.detail || err?.message || '确认失败'
    ElMessage.error(msg)
  } finally {
    confirming.value = false
  }
}

// Refresh (re-analyze current directory)
const handleRefresh = async () => {
  if (!result.value) return
  directory.value = historyList.value.find(h => h.task_id === result.value!.task_id)?.directory || ''
  if (!directory.value) return
  await handleAnalyze()
}

// Delete history
const handleDeleteHistory = async () => {
  if (!result.value) return
  try {
    await ElMessageBox.confirm('确认删除此历史记录？删除后无法恢复。', '删除历史', {
      confirmButtonText: '删除',
      cancelButtonText: '取消',
      type: 'warning',
    })
  } catch {
    return
  }
  try {
    await deleteHistoryTask(result.value.task_id)
    ElMessage.success('已删除')
    result.value = null
    selectedHistoryId.value = null
    historyList.value = await getHistory()
  } catch {
    ElMessage.error('删除失败')
  }
}
</script>

<style scoped>
.auto-classify-page {
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.card-title {
  font-size: 15px;
  font-weight: 600;
  color: #303133;
}
.input-card {
  margin-bottom: 0;
}
.input-row {
  display: flex;
  align-items: center;
  gap: 12px;
}
.analyze-progress {
  margin-top: 16px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.summary-bar {
  display: flex;
  gap: 12px;
  flex-wrap: wrap;
}
.category-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.category-card {
  background: #fff;
  border: 2px solid #e4e7ed;
  border-radius: 8px;
  padding: 12px;
  cursor: pointer;
  transition: border-color 0.2s;
}
.category-card:hover {
  border-color: #409EFF;
}
.category-card.active {
  border-color: #409EFF;
  box-shadow: 0 0 0 1px #409EFF;
}
.cat-header {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}
.cat-name-input {
  flex: 1;
}
.cat-name-input :deep(.el-input__inner) {
  font-weight: 600;
  font-size: 14px;
}
.cat-stats {
  display: flex;
  gap: 6px;
  margin-bottom: 6px;
  flex-wrap: wrap;
}
.cat-metrics {
  font-size: 12px;
  color: #909399;
  display: flex;
  gap: 12px;
}
.cat-reps {
  display: flex;
  gap: 4px;
  margin-top: 8px;
}
.rep-thumb {
  width: 36px;
  height: 36px;
  background: #f5f7fa;
  border-radius: 4px;
  overflow: hidden;
  border: 1px solid #e4e7ed;
}
.rep-thumb img, .thumb-img {
  width: 100%;
  height: 100%;
  object-fit: cover;
}
.chart-card {
  margin-bottom: 0;
}
.review-card {
  margin-top: 0;
}
.review-filters {
  display: flex;
  gap: 8px;
  align-items: center;
}
.image-grid {
  min-height: 100px;
}
.image-card {
  margin-bottom: 10px;
  cursor: pointer;
  transition: transform 0.15s;
}
.image-card:hover {
  transform: translateY(-2px);
}
.image-card.ng-card {
  border: 2px solid #F56C6C;
}
.image-placeholder {
  height: 80px;
  background: #f5f7fa;
  border-radius: 4px;
  display: flex;
  align-items: center;
  justify-content: center;
  margin: -20px -20px 8px -20px;
  overflow: hidden;
}
.image-info {
  text-align: center;
}
.image-filename {
  font-size: 11px;
  color: #909399;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  margin-bottom: 4px;
}
.image-tags {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 4px;
}
.confidence-text {
  font-size: 11px;
  color: #909399;
}
.action-bar {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 16px 0;
  border-top: 1px solid #ebeef5;
}
</style>
