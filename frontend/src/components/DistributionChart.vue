<template>
  <div class="distribution-chart">
    <!-- Metrics cards -->
    <div class="metrics-row">
      <div class="metric-card">
        <div class="metric-value" :class="healthClass">{{ data.health_score.toFixed(1) }}%</div>
        <div class="metric-label">
          健康度
          <el-tooltip content="所有样本中，落在OK样本95%置信边界内的比例。基于多原型：每个样本到最近的OK子簇质心的距离。越高说明模型特征空间越紧凑，一般 >90% 为健康。" placement="top">
            <el-icon :size="14" class="tip-icon"><QuestionFilled /></el-icon>
          </el-tooltip>
        </div>
      </div>
      <div class="metric-card">
        <div class="metric-value">{{ data.silhouette_score.toFixed(4) }}</div>
        <div class="metric-label">
          轮廓系数
          <el-tooltip content="衡量OK与NG两类样本的宏观分离程度，范围 [-1, 1]。>0.5 表示类间分离良好，<0.25 表示两类特征重叠严重。" placement="top">
            <el-icon :size="14" class="tip-icon"><QuestionFilled /></el-icon>
          </el-tooltip>
        </div>
      </div>
      <div class="metric-card">
        <div class="metric-value">{{ data.ok_compactness.toFixed(4) }}</div>
        <div class="metric-label">
          OK紧密度
          <el-tooltip content="OK各子簇内平均余弦距离的加权平均。值越小，说明每个子簇内部越紧凑。多原型模式下比全局紧密度更准确。" placement="top">
            <el-icon :size="14" class="tip-icon"><QuestionFilled /></el-icon>
          </el-tooltip>
        </div>
      </div>
      <div class="metric-card" v-if="data.ok_cluster_count != null">
        <div class="metric-value">{{ data.ok_cluster_count }} / {{ data.ng_cluster_count }}</div>
        <div class="metric-label">
          子簇数(OK/NG)
          <el-tooltip content="DBSCAN自动发现的类内子簇数量。子簇越多，说明OK/NG类内部的特征模式越多样化（如不同光照、角度）。" placement="top">
            <el-icon :size="14" class="tip-icon"><QuestionFilled /></el-icon>
          </el-tooltip>
        </div>
      </div>
      <div class="metric-card">
        <div class="metric-value">{{ data.total_samples }}</div>
        <div class="metric-label">样本总数</div>
      </div>
      <div class="metric-card">
        <div class="metric-value ok-text">{{ data.ok_count }}</div>
        <div class="metric-label">OK样本</div>
      </div>
      <div class="metric-card">
        <div class="metric-value ng-text">{{ data.ng_count }}</div>
        <div class="metric-label">NG样本</div>
      </div>
    </div>

    <!-- t-SNE scatter chart -->
    <div class="chart-container">
      <v-chart :option="chartOption" autoresize style="height: 420px; width: 100%" />
    </div>

    <!-- Sub-cluster metrics table -->
    <div v-if="data.cluster_metrics && data.cluster_metrics.length > 0" class="cluster-table-section">
      <el-divider content-position="left">子簇详情</el-divider>
      <el-table :data="data.cluster_metrics" stripe size="small" style="width: 100%">
        <el-table-column prop="type" label="类型" width="80">
          <template #default="{ row }">
            <el-tag :type="row.type === 'OK' ? 'success' : 'danger'" size="small">{{ row.type }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="cluster_id" label="簇ID" width="80" />
        <el-table-column prop="sample_count" label="样本数" width="90" />
        <el-table-column prop="compactness" label="紧密度" width="100">
          <template #default="{ row }">
            <span :class="compactnessClass(row.compactness)">{{ row.compactness.toFixed(4) }}</span>
          </template>
        </el-table-column>
        <el-table-column prop="avg_intra_similarity" label="簇内相似度">
          <template #default="{ row }">
            <el-progress
              :percentage="Math.round(row.avg_intra_similarity * 100)"
              :stroke-width="12"
              :color="row.avg_intra_similarity >= 0.8 ? '#67C23A' : row.avg_intra_similarity >= 0.5 ? '#E6A23C' : '#F56C6C'"
            />
          </template>
        </el-table-column>
      </el-table>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { QuestionFilled } from '@element-plus/icons-vue'
import type { DistributionData } from '../types'

const props = defineProps<{
  data: DistributionData
}>()

const healthClass = computed(() => {
  if (props.data.health_score >= 95) return 'health-good'
  if (props.data.health_score >= 80) return 'health-warn'
  return 'health-bad'
})

const compactnessClass = (val: number) => {
  if (val <= 0.15) return 'compact-good'
  if (val <= 0.30) return 'compact-warn'
  return 'compact-bad'
}

// Color palette for sub-clusters
const OK_COLORS = ['#67C23A', '#85ce61', '#a4da87', '#b3e19d', '#c2e7b0']
const NG_COLORS = ['#F56C6C', '#f78989', '#fab6b6', '#fbc4c4', '#fde2e2']

const chartOption = computed(() => {
  const hasClusters = props.data.tsne_clusters && props.data.tsne_clusters.length > 0

  if (hasClusters) {
    // Multi-prototype mode: color by sub-cluster
    const clusterMap = new Map<string, { points: number[][]; color: string }>()

    for (let i = 0; i < props.data.tsne_x.length; i++) {
      const clusterLabel = props.data.tsne_clusters![i]
      if (!clusterMap.has(clusterLabel)) {
        const isOK = clusterLabel.startsWith('OK')
        const idx = parseInt(clusterLabel.split('_')[1]) || 0
        const palette = isOK ? OK_COLORS : NG_COLORS
        clusterMap.set(clusterLabel, {
          points: [],
          color: palette[idx % palette.length],
        })
      }
      clusterMap.get(clusterLabel)!.points.push([props.data.tsne_x[i], props.data.tsne_y[i]])
    }

    const series = Array.from(clusterMap.entries()).map(([name, { points, color }]) => ({
      name,
      type: 'scatter' as const,
      data: points,
      itemStyle: { color, opacity: 0.7 },
      symbolSize: name.startsWith('NG') ? 8 : 5,
      emphasis: { itemStyle: { opacity: 1 } },
    }))

    return {
      title: {
        text: 't-SNE 特征分布（按子簇着色）',
        left: 'center',
        textStyle: { color: '#303133', fontSize: 14 },
      },
      tooltip: {
        trigger: 'item' as const,
        formatter: (params: { seriesName: string; data: number[] }) => {
          return `${params.seriesName}<br/>x: ${params.data[0].toFixed(2)}<br/>y: ${params.data[1].toFixed(2)}`
        },
      },
      legend: {
        type: 'scroll' as const,
        top: 30,
        textStyle: { color: '#606266', fontSize: 11 },
      },
      grid: { top: 60, left: 60, right: 30, bottom: 50 },
      xAxis: {
        type: 'value' as const,
        name: 't-SNE 1',
        nameTextStyle: { color: '#909399' },
        axisLine: { lineStyle: { color: '#dcdfe6' } },
        splitLine: { lineStyle: { color: '#ebeef5' } },
      },
      yAxis: {
        type: 'value' as const,
        name: 't-SNE 2',
        nameTextStyle: { color: '#909399' },
        axisLine: { lineStyle: { color: '#dcdfe6' } },
        splitLine: { lineStyle: { color: '#ebeef5' } },
      },
      dataZoom: [
        { type: 'inside' as const },
        { type: 'slider' as const, height: 20, bottom: 5 },
      ],
      series,
    }
  }

  // Legacy mode: 2-color OK/NG
  const okPoints: number[][] = []
  const ngPoints: number[][] = []

  for (let i = 0; i < props.data.tsne_x.length; i++) {
    const point = [props.data.tsne_x[i], props.data.tsne_y[i]]
    if (props.data.tsne_labels[i] === 'OK') {
      okPoints.push(point)
    } else {
      ngPoints.push(point)
    }
  }

  return {
    title: {
      text: 't-SNE 特征分布',
      left: 'center',
      textStyle: { color: '#303133', fontSize: 14 },
    },
    tooltip: {
      trigger: 'item' as const,
      formatter: (params: { seriesName: string; data: number[] }) => {
        return `${params.seriesName}<br/>x: ${params.data[0].toFixed(2)}<br/>y: ${params.data[1].toFixed(2)}`
      },
    },
    legend: {
      data: ['OK', 'NG'],
      top: 30,
      textStyle: { color: '#606266' },
    },
    grid: { top: 60, left: 60, right: 30, bottom: 50 },
    xAxis: {
      type: 'value' as const,
      name: 't-SNE 1',
      nameTextStyle: { color: '#909399' },
      axisLine: { lineStyle: { color: '#dcdfe6' } },
      splitLine: { lineStyle: { color: '#ebeef5' } },
    },
    yAxis: {
      type: 'value' as const,
      name: 't-SNE 2',
      nameTextStyle: { color: '#909399' },
      axisLine: { lineStyle: { color: '#dcdfe6' } },
      splitLine: { lineStyle: { color: '#ebeef5' } },
    },
    dataZoom: [
      { type: 'inside' as const },
      { type: 'slider' as const, height: 20, bottom: 5 },
    ],
    series: [
      {
        name: 'OK',
        type: 'scatter' as const,
        data: okPoints,
        itemStyle: { color: '#67C23A', opacity: 0.6 },
        symbolSize: 5,
        emphasis: { itemStyle: { opacity: 1 } },
      },
      {
        name: 'NG',
        type: 'scatter' as const,
        data: ngPoints,
        itemStyle: { color: '#F56C6C', opacity: 0.8 },
        symbolSize: 8,
        emphasis: { itemStyle: { opacity: 1 } },
      },
    ],
  }
})
</script>

<style scoped>
.distribution-chart {
  padding: 8px 0;
}
.metrics-row {
  display: flex;
  gap: 12px;
  margin-bottom: 16px;
  flex-wrap: wrap;
}
.metric-card {
  background: #ffffff;
  border: 1px solid #e4e7ed;
  border-radius: 6px;
  padding: 10px 16px;
  min-width: 110px;
  text-align: center;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
}
.metric-value {
  font-size: 20px;
  font-weight: 600;
  color: #303133;
}
.metric-label {
  font-size: 12px;
  color: #909399;
  margin-top: 4px;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 4px;
}
.tip-icon {
  color: #c0c4cc;
  cursor: help;
  transition: color 0.2s;
}
.tip-icon:hover {
  color: #1b2a4a;
}
.health-good { color: #67C23A; }
.health-warn { color: #E6A23C; }
.health-bad { color: #F56C6C; }
.compact-good { color: #67C23A; }
.compact-warn { color: #E6A23C; }
.compact-bad { color: #F56C6C; }
.ok-text { color: #67C23A; }
.ng-text { color: #F56C6C; }
.chart-container {
  background: #ffffff;
  border: 1px solid #e4e7ed;
  border-radius: 6px;
  padding: 8px;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
}
.cluster-table-section {
  margin-top: 16px;
}
</style>
