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
      <el-tab-pane label="数据集" name="dataset">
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
              type="primary"
              style="margin-left: auto"
              @click="showImportDialog = true"
            >
              导入图片
            </el-button>
          </div>

          <!-- Image grid -->
          <ImageGrid
            :images="images"
            :loading="imagesLoading"
            @click-image="openLabelDialog"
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

      <el-tab-pane label="分类视图" name="classify">
        <el-empty description="分类视图功能开发中..." />
      </el-tab-pane>

      <el-tab-pane label="训练管理" name="train">
        <el-empty description="训练管理功能开发中..." />
      </el-tab-pane>

      <el-tab-pane label="版本管理" name="version">
        <el-empty description="版本管理功能开发中..." />
      </el-tab-pane>

      <el-tab-pane label="推理测试" name="infer">
        <el-empty description="推理测试功能开发中..." />
      </el-tab-pane>

      <el-tab-pane label="相似度分析" name="similarity">
        <el-empty description="相似度分析功能开发中..." />
      </el-tab-pane>
    </el-tabs>

    <!-- Import dialog -->
    <el-dialog v-model="showImportDialog" title="导入图片" width="520px">
      <el-form :model="importForm" label-width="100px">
        <el-form-item label="批次ID">
          <el-input v-model="importForm.batch_id" placeholder="请输入批次ID" />
        </el-form-item>
        <el-form-item label="图片路径列表">
          <el-input
            v-model="importForm.pathsText"
            type="textarea"
            :rows="8"
            placeholder="每行一个图片路径，例如：&#10;/data/resources/batch1/001_OK.jpg&#10;/data/resources/batch1/002_NG.jpg&#10;&#10;系统将根据文件名中的 _OK 或 _NG 后缀自动识别标签"
          />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="showImportDialog = false">取消</el-button>
        <el-button type="primary" :loading="importing" @click="handleImport">导入</el-button>
      </template>
    </el-dialog>

    <!-- Label edit dialog -->
    <el-dialog v-model="showLabelDialog" title="修改标签" width="360px">
      <div v-if="selectedImage" style="margin-bottom: 12px; color: #606266">
        文件: {{ fileName(selectedImage.file_path) }}
      </div>
      <el-select v-model="newLabel" style="width: 100%">
        <el-option label="OK" value="OK" />
        <el-option label="NG" value="NG" />
        <el-option label="NA" value="NA" />
      </el-select>
      <template #footer>
        <el-button @click="showLabelDialog = false">取消</el-button>
        <el-button type="primary" :loading="updatingLabel" @click="handleUpdateLabel">确定</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, computed } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import ImageGrid from '../components/ImageGrid.vue'
import { getImages, getImageStats, getBatches, importImages, updateImageLabel } from '../api/images'
import { getModel } from '../api/models'
import type { Model, ImageRecord, ImageStats } from '../types'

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
  pathsText: '',
})

// Label dialog
const showLabelDialog = ref(false)
const selectedImage = ref<ImageRecord | null>(null)
const newLabel = ref('')
const updatingLabel = ref(false)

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
    images.value = Array.isArray(res) ? res : []
    // Total is approximated from stats when no server-side total is returned
    // We use the stats total for display, though filtering may change actual count
    total.value = stats.value.total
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
  if (!importForm.value.pathsText.trim()) {
    ElMessage.warning('请输入图片路径列表')
    return
  }

  const imageData = parseImportPaths(importForm.value.pathsText)
  if (imageData.length === 0) {
    ElMessage.warning('未检测到有效路径')
    return
  }

  importing.value = true
  try {
    await importImages({
      model_id: modelId,
      batch_id: importForm.value.batch_id.trim(),
      images: imageData,
    })
    ElMessage.success(`成功导入 ${imageData.length} 张图片`)
    showImportDialog.value = false
    importForm.value = { batch_id: '', pathsText: '' }
    // Reload dataset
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

// Extract filename from path
const fileName = (path: string) => {
  const parts = path.split('/')
  return parts[parts.length - 1] || path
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
</style>
