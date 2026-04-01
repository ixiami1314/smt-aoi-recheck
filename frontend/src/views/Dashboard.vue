<template>
  <div class="dashboard">
    <el-row :gutter="16">
      <!-- GPU 状态卡片 -->
      <el-col :span="12">
        <el-card shadow="hover" class="glow-card">
          <template #header>
            <div class="card-header">
              <div class="card-title">
                <el-icon class="card-icon cyan"><Cpu /></el-icon>
                <span>GPU 状态</span>
              </div>
            </div>
          </template>
          <div v-if="gpuLoading" class="loading-wrapper">
            <el-skeleton :rows="4" animated />
          </div>
          <div v-else-if="gpuError" class="error-wrapper">
            <el-text type="danger">{{ gpuError }}</el-text>
          </div>
          <div v-else-if="gpuInfo" class="gpu-info">
            <el-descriptions :column="1" border size="default">
              <el-descriptions-item label="GPU 名称">{{ gpuInfo.name }}</el-descriptions-item>
              <el-descriptions-item label="显存使用">
                {{ formatMemory(gpuInfo.memory_used) }} / {{ formatMemory(gpuInfo.memory_total) }}
              </el-descriptions-item>
            </el-descriptions>
            <div class="progress-section">
              <div class="progress-item">
                <span class="progress-label">显存占用</span>
                <el-progress
                  :percentage="memoryPercent"
                  :stroke-width="18"
                  :text-inside="true"
                  :format="() => memoryPercent + '%'"
                  color="#1b2a4a"
                />
              </div>
              <div class="progress-item">
                <span class="progress-label">GPU 利用率</span>
                <el-progress
                  :percentage="gpuInfo!.utilization"
                  :stroke-width="18"
                  :text-inside="true"
                  :color="utilizationColor"
                  :format="() => gpuInfo!.utilization + '%'"
                />
              </div>
            </div>
          </div>
          <div v-else class="empty-wrapper">
            <el-text type="info">暂无 GPU 信息</el-text>
          </div>
        </el-card>
      </el-col>

      <!-- 系统信息卡片 -->
      <el-col :span="12">
        <el-card shadow="hover" class="glow-card">
          <template #header>
            <div class="card-header">
              <div class="card-title">
                <el-icon class="card-icon green"><InfoFilled /></el-icon>
                <span>系统信息</span>
              </div>
            </div>
          </template>
          <div v-if="sysLoading" class="loading-wrapper">
            <el-skeleton :rows="4" animated />
          </div>
          <div v-else-if="sysError" class="error-wrapper">
            <el-text type="danger">{{ sysError }}</el-text>
          </div>
          <div v-else-if="systemInfo" class="system-info">
            <el-descriptions :column="1" border size="default">
              <el-descriptions-item label="Python 版本">
                {{ systemInfo.python_version }}
              </el-descriptions-item>
              <el-descriptions-item label="PyTorch 版本">
                {{ systemInfo.torch_version }}
              </el-descriptions-item>
              <el-descriptions-item label="CUDA 可用">
                <el-tag :type="systemInfo.cuda_available ? 'success' : 'danger'" size="small">
                  {{ systemInfo.cuda_available ? '是' : '否' }}
                </el-tag>
              </el-descriptions-item>
              <el-descriptions-item label="GPU 数量">
                {{ systemInfo.gpu_count }}
              </el-descriptions-item>
            </el-descriptions>
          </div>
          <div v-else class="empty-wrapper">
            <el-text type="info">暂无系统信息</el-text>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <el-row :gutter="16" style="margin-top: 16px">
      <!-- 模型概览卡片 -->
      <el-col :span="12">
        <el-card shadow="hover" class="glow-card">
          <template #header>
            <div class="card-header">
              <div class="card-title">
                <el-icon class="card-icon cyan"><Box /></el-icon>
                <span>模型概览</span>
              </div>
              <el-tag size="small" type="info">共 {{ models.length }} 个</el-tag>
            </div>
          </template>
          <div v-if="modelsLoading" class="loading-wrapper">
            <el-skeleton :rows="3" animated />
          </div>
          <div v-else-if="modelsError" class="error-wrapper">
            <el-text type="danger">{{ modelsError }}</el-text>
          </div>
          <div v-else-if="models.length > 0" class="model-list">
            <div v-for="model in models" :key="model.id" class="model-item">
              <div class="model-item-main">
                <span class="model-name">{{ model.name }}</span>
                <el-tag size="small" type="info">{{ model.type }}</el-tag>
              </div>
              <div class="model-item-meta">
                <span v-if="model.active_version_id" class="model-version">
                  活跃版本: v{{ model.active_version_id }}
                </span>
                <span v-else class="model-version model-version--none">无活跃版本</span>
              </div>
            </div>
          </div>
          <div v-else class="empty-wrapper">
            <el-text type="info">暂无模型，点击右侧创建</el-text>
          </div>
        </el-card>
      </el-col>

      <!-- 快捷操作卡片 -->
      <el-col :span="12">
        <el-card shadow="hover" class="glow-card">
          <template #header>
            <div class="card-header">
              <div class="card-title">
                <el-icon class="card-icon green"><Promotion /></el-icon>
                <span>快捷操作</span>
              </div>
            </div>
          </template>
          <div class="quick-actions">
            <el-button type="primary" @click="$router.push('/models')">
              <el-icon style="margin-right: 4px"><Grid /></el-icon>
              查看模型列表
            </el-button>
            <el-button @click="$router.push('/system')">
              <el-icon style="margin-right: 4px"><Monitor /></el-icon>
              系统监控
            </el-button>
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { getGpuInfo, getSystemInfo } from '../api/system'
import { getModels } from '../api/models'
import type { GpuInfo, SystemInfo, Model } from '../types'

// GPU 状态
const gpuInfo = ref<GpuInfo | null>(null)
const gpuLoading = ref(false)
const gpuError = ref('')

// 系统信息
const systemInfo = ref<SystemInfo | null>(null)
const sysLoading = ref(false)
const sysError = ref('')

// 模型列表
const models = ref<Model[]>([])
const modelsLoading = ref(false)
const modelsError = ref('')

// GPU 显存使用百分比
const memoryPercent = computed(() => {
  if (!gpuInfo.value || gpuInfo.value.memory_total === 0) return 0
  return Math.round((gpuInfo.value.memory_used / gpuInfo.value.memory_total) * 100)
})

// GPU 利用率颜色
const utilizationColor = computed(() => {
  const v = gpuInfo.value?.utilization ?? 0
  if (v < 30) return '#67C23A'
  if (v < 70) return '#E6A23C'
  return '#F56C6C'
})

// 格式化显存 (MB -> GB)
function formatMemory(mb: number): string {
  if (mb >= 1024) {
    return (mb / 1024).toFixed(1) + ' GB'
  }
  return mb + ' MB'
}

onMounted(async () => {
  // 并发请求三个接口
  const fetchGpu = async () => {
    gpuLoading.value = true
    try {
      gpuInfo.value = await getGpuInfo()
    } catch (e: any) {
      gpuError.value = e?.response?.data?.detail || e?.message || '获取 GPU 信息失败'
    } finally {
      gpuLoading.value = false
    }
  }

  const fetchSystem = async () => {
    sysLoading.value = true
    try {
      systemInfo.value = await getSystemInfo()
    } catch (e: any) {
      sysError.value = e?.response?.data?.detail || e?.message || '获取系统信息失败'
    } finally {
      sysLoading.value = false
    }
  }

  const fetchModels = async () => {
    modelsLoading.value = true
    try {
      models.value = await getModels()
    } catch (e: any) {
      modelsError.value = e?.response?.data?.detail || e?.message || '获取模型列表失败'
    } finally {
      modelsLoading.value = false
    }
  }

  await Promise.all([fetchGpu(), fetchSystem(), fetchModels()])
})
</script>

<style scoped>
.dashboard {
  padding: 4px 0;
}

.glow-card {
  transition: box-shadow 0.3s ease;
}
.glow-card:hover {
  box-shadow: 0 0 15px rgba(0, 212, 255, 0.08);
}

.card-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-weight: 600;
  font-size: 15px;
}

.card-title {
  display: flex;
  align-items: center;
  gap: 8px;
}

.card-icon {
  font-size: 18px;
}
.card-icon.cyan {
  color: #1b2a4a;
}
.card-icon.green {
  color: #67C23A;
}

.loading-wrapper,
.error-wrapper,
.empty-wrapper {
  padding: 12px 0;
  text-align: center;
}

.gpu-info .progress-section {
  margin-top: 16px;
}

.progress-item {
  margin-bottom: 12px;
}

.progress-item:last-child {
  margin-bottom: 0;
}

.progress-label {
  display: block;
  margin-bottom: 6px;
  font-size: 13px;
  color: #909399;
}

.model-list {
  max-height: 260px;
  overflow-y: auto;
}

.model-item {
  padding: 10px 0;
  border-bottom: 1px solid #ebeef5;
}

.model-item:last-child {
  border-bottom: none;
}

.model-item-main {
  display: flex;
  align-items: center;
  gap: 8px;
}

.model-name {
  font-size: 14px;
  font-weight: 500;
  color: #303133;
}

.model-item-meta {
  margin-top: 4px;
  font-size: 12px;
  color: #909399;
}

.model-version--none {
  color: #c0c4cc;
}

.quick-actions {
  display: flex;
  gap: 12px;
  padding: 8px 0;
}
</style>
