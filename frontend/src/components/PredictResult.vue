<template>
  <el-card class="predict-result-card" shadow="hover">
    <template #header>
      <div style="display: flex; align-items: center; gap: 8px;">
        <el-icon style="color: #1b2a4a;"><Aim /></el-icon>
        <span class="result-title">推理结果</span>
      </div>
    </template>

    <div class="result-content">
      <!-- Prediction label -->
      <div class="prediction-label">
        <span :class="predictionClass" class="label-text">
          {{ result.prediction }}
        </span>
      </div>

      <!-- Confidence -->
      <div class="confidence-section">
        <div class="section-label">置信度</div>
        <el-progress
          :percentage="confidencePercent"
          :color="progressColor"
          :stroke-width="18"
          :text-inside="true"
        />
      </div>

      <!-- Probabilities -->
      <div class="probabilities-section" v-if="result.probabilities">
        <div class="section-label">概率分布</div>
        <div class="prob-bar">
          <div class="prob-item">
            <span class="prob-label ok-label">OK</span>
            <el-progress
              :percentage="(result.probabilities.OK * 100)"
              :stroke-width="12"
              :show-text="true"
              :format="(p: number) => p.toFixed(1) + '%'"
              color="#67C23A"
            />
          </div>
          <div class="prob-item">
            <span class="prob-label ng-label">NG</span>
            <el-progress
              :percentage="(result.probabilities.NG * 100)"
              :stroke-width="12"
              :show-text="true"
              :format="(p: number) => p.toFixed(1) + '%'"
              color="#F56C6C"
            />
          </div>
        </div>
      </div>

      <!-- Inference time -->
      <div class="time-section" v-if="result.inference_time_ms || result.total_time_ms">
        <div class="section-label">推理耗时</div>
        <div class="time-info">
          <el-tag v-if="result.inference_time_ms" type="info" size="small">
            推理: {{ result.inference_time_ms.toFixed(1) }} ms
          </el-tag>
          <el-tag v-if="result.total_time_ms" type="info" size="small">
            总耗时: {{ result.total_time_ms.toFixed(1) }} ms
          </el-tag>
        </div>
      </div>
    </div>
  </el-card>
</template>

<script setup lang="ts">
import { computed } from 'vue'

interface PredictResultData {
  prediction: string
  confidence: number
  probabilities?: { OK: number; NG: number }
  inference_time_ms?: number
  total_time_ms?: number
}

const props = defineProps<{
  result: PredictResultData
}>()

const confidencePercent = computed(() => {
  return Math.round(props.result.confidence * 100)
})

const predictionClass = computed(() => {
  return props.result.prediction === 'OK' ? 'ok-prediction' : 'ng-prediction'
})

const progressColor = computed(() => {
  return props.result.prediction === 'OK' ? '#67C23A' : '#F56C6C'
})
</script>

<style scoped>
.predict-result-card {
  max-width: 500px;
}
.result-title {
  font-size: 16px;
  font-weight: 600;
  color: #303133;
}
.result-content {
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.prediction-label {
  text-align: center;
  padding: 12px 0;
}
.label-text {
  font-size: 36px;
  font-weight: 700;
  letter-spacing: 4px;
}
.ok-prediction {
  color: #67C23A;
}
.ng-prediction {
  color: #F56C6C;
}
.section-label {
  font-size: 13px;
  color: #909399;
  margin-bottom: 6px;
}
.probabilities-section {
  margin-top: 4px;
}
.prob-bar {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.prob-item {
  display: flex;
  align-items: center;
  gap: 8px;
}
.prob-item .el-progress {
  flex: 1;
}
.prob-label {
  font-size: 13px;
  font-weight: 600;
  width: 24px;
  text-align: center;
}
.ok-label {
  color: #67C23A;
}
.ng-label {
  color: #F56C6C;
}
.time-info {
  display: flex;
  gap: 8px;
}
</style>
