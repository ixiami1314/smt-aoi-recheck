<template>
  <div class="image-grid">
    <el-row :gutter="12">
      <el-col :span="4" v-for="img in images" :key="img.id">
        <el-card
          class="image-card"
          shadow="hover"
          @click="$emit('click-image', img)"
        >
          <!-- Placeholder for image thumbnail since server paths are not directly accessible -->
          <div class="image-placeholder">
            <el-icon :size="32" color="#c0c4cc"><Picture /></el-icon>
          </div>
          <div class="image-info">
            <div class="image-filename" :title="fileName(img.file_path)">
              {{ fileName(img.file_path) }}
            </div>
            <el-tag
              :type="tagType(img.label)"
              size="small"
              class="label-tag"
            >
              {{ img.label }}
            </el-tag>
          </div>
        </el-card>
      </el-col>
    </el-row>
    <el-skeleton v-if="loading" :rows="3" animated />
    <el-empty v-if="!loading && images.length === 0" description="暂无图片数据" />
  </div>
</template>

<script setup lang="ts">
import { Picture } from '@element-plus/icons-vue'
import type { ImageRecord } from '../types'

defineProps<{
  images: ImageRecord[]
  loading: boolean
}>()

defineEmits<{
  'click-image': [image: ImageRecord]
}>()

const fileName = (path: string) => {
  const parts = path.split('/')
  return parts[parts.length - 1] || path
}

const tagType = (label: string): 'success' | 'danger' | 'info' => {
  if (label === 'OK') return 'success'
  if (label === 'NG') return 'danger'
  return 'info'
}
</script>

<style scoped>
.image-grid {
  margin-top: 12px;
}
.image-card {
  cursor: pointer;
  margin-bottom: 12px;
  transition: transform 0.15s;
}
.image-card:hover {
  transform: translateY(-2px);
}
.image-placeholder {
  height: 100px;
  background: #f5f7fa;
  border-radius: 4px;
  display: flex;
  align-items: center;
  justify-content: center;
}
.image-info {
  margin-top: 8px;
  text-align: center;
}
.image-filename {
  font-size: 12px;
  color: #606266;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  margin-bottom: 4px;
}
.label-tag {
  min-width: 40px;
  text-align: center;
}
</style>
