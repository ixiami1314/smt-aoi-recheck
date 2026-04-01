<template>
  <div class="system-monitor">
    <el-row :gutter="20">
      <!-- GPU 状态卡片 -->
      <el-col :span="8">
        <el-card shadow="hover" class="glow-card">
          <template #header>
            <div class="card-header">
              <el-icon class="card-icon cyan"><Monitor /></el-icon>
              <span>GPU 状态</span>
            </div>
          </template>
          <div v-loading="gpuLoading">
            <template v-if="gpuInfo">
              <el-descriptions :column="1" border>
                <el-descriptions-item label="GPU 名称">
                  {{ gpuInfo.name }}
                </el-descriptions-item>
                <el-descriptions-item label="显存使用">
                  <div class="progress-row">
                    <span class="progress-text">
                      {{ gpuInfo.memory_used }} / {{ gpuInfo.memory_total }} MB
                    </span>
                    <el-progress
                      :percentage="memoryPercent"
                      :stroke-width="16"
                      :color="progressColor(memoryPercent)"
                    />
                  </div>
                </el-descriptions-item>
                <el-descriptions-item label="GPU 利用率">
                  <div class="progress-row">
                    <span class="progress-text">{{ gpuInfo.utilization }}%</span>
                    <el-progress
                      :percentage="gpuInfo.utilization"
                      :stroke-width="16"
                      :color="progressColor(gpuInfo.utilization)"
                    />
                  </div>
                </el-descriptions-item>
              </el-descriptions>
            </template>
            <el-empty v-else-if="!gpuLoading" description="无法获取 GPU 信息" />
          </div>
        </el-card>
      </el-col>

      <!-- 系统信息卡片 -->
      <el-col :span="8">
        <el-card shadow="hover" class="glow-card">
          <template #header>
            <div class="card-header">
              <el-icon class="card-icon green"><InfoFilled /></el-icon>
              <span>系统信息</span>
            </div>
          </template>
          <div v-loading="sysLoading">
            <template v-if="sysInfo">
              <el-descriptions :column="1" border>
                <el-descriptions-item label="Python 版本">
                  {{ sysInfo.python_version }}
                </el-descriptions-item>
                <el-descriptions-item label="PyTorch 版本">
                  {{ sysInfo.torch_version }}
                </el-descriptions-item>
                <el-descriptions-item label="CUDA 可用">
                  <el-tag :type="sysInfo.cuda_available ? 'success' : 'danger'">
                    {{ sysInfo.cuda_available ? '可用' : '不可用' }}
                  </el-tag>
                </el-descriptions-item>
                <el-descriptions-item label="GPU 数量">
                  {{ sysInfo.gpu_count }}
                </el-descriptions-item>
              </el-descriptions>
            </template>
            <el-empty v-else-if="!sysLoading" description="无法获取系统信息" />
          </div>
        </el-card>
      </el-col>

      <!-- 服务健康状态卡片 -->
      <el-col :span="8">
        <el-card shadow="hover" class="glow-card">
          <template #header>
            <div class="card-header">
              <el-icon class="card-icon green"><CircleCheck /></el-icon>
              <span>服务健康状态</span>
            </div>
          </template>
          <div v-loading="healthLoading">
            <template v-if="healthData">
              <el-descriptions :column="1" border>
                <el-descriptions-item label="服务状态">
                  <el-tag type="success">运行中</el-tag>
                </el-descriptions-item>
                <el-descriptions-item label="响应数据">
                  <pre class="health-json">{{ formatHealth }}</pre>
                </el-descriptions-item>
              </el-descriptions>
            </template>
            <el-result
              v-else-if="!healthLoading"
              icon="error"
              title="服务不可用"
              sub-title="无法连接到后端服务"
            />
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { Monitor, InfoFilled, CircleCheck } from '@element-plus/icons-vue'
import { getGpuInfo, getSystemInfo, getHealth } from '../api/system'
import type { GpuInfo, SystemInfo } from '../types'

const gpuInfo = ref<GpuInfo | null>(null)
const sysInfo = ref<SystemInfo | null>(null)
const healthData = ref<any>(null)

const gpuLoading = ref(false)
const sysLoading = ref(false)
const healthLoading = ref(false)

const memoryPercent = computed(() => {
  if (!gpuInfo.value || !gpuInfo.value.memory_total) return 0
  return Math.round((gpuInfo.value.memory_used / gpuInfo.value.memory_total) * 100)
})

const formatHealth = computed(() => {
  return JSON.stringify(healthData.value, null, 2)
})

function progressColor(percent: number): string {
  if (percent < 60) return '#67C23A'
  if (percent < 85) return '#E6A23C'
  return '#F56C6C'
}

onMounted(async () => {
  const [gpuPromise, sysPromise, healthPromise] = [
    (async () => {
      gpuLoading.value = true
      try {
        gpuInfo.value = await getGpuInfo()
      } catch {
        gpuInfo.value = null
      } finally {
        gpuLoading.value = false
      }
    })(),
    (async () => {
      sysLoading.value = true
      try {
        sysInfo.value = await getSystemInfo()
      } catch {
        sysInfo.value = null
      } finally {
        sysLoading.value = false
      }
    })(),
    (async () => {
      healthLoading.value = true
      try {
        healthData.value = await getHealth()
      } catch {
        healthData.value = null
      } finally {
        healthLoading.value = false
      }
    })(),
  ]

  await Promise.all([gpuPromise, sysPromise, healthPromise])
})
</script>

<style scoped>
.system-monitor {
  padding: 20px;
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
  gap: 8px;
  font-size: 16px;
  font-weight: 600;
  color: #303133;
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

.progress-row {
  width: 100%;
}

.progress-text {
  display: block;
  margin-bottom: 6px;
  font-size: 13px;
  color: #909399;
}

.health-json {
  margin: 0;
  font-size: 12px;
  white-space: pre-wrap;
  word-break: break-all;
  color: #909399;
}
</style>
