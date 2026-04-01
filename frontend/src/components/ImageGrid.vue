<template>
  <div class="image-grid">
    <el-row :gutter="12">
      <el-col :span="4" v-for="img in images" :key="img.id">
        <el-card
          class="image-card"
          shadow="hover"
          :class="{ 'image-card--selected': isSelected(img.id) }"
          @click="handleClick(img)"
        >
          <!-- Selection checkbox overlay -->
          <div v-if="selectMode" class="image-checkbox" @click.stop="toggleSelect(img.id)">
            <el-icon :size="20" :color="isSelected(img.id) ? '#409EFF' : '#C0C4CC'">
              <CircleCheckFilled v-if="isSelected(img.id)" />
              <CircleCheck v-else />
            </el-icon>
          </div>
          <div class="image-preview">
            <img
              :src="`/api/images/${img.id}/file`"
              :alt="fileName(img.file_path)"
              loading="lazy"
              @error="onImageError"
            />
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
import { CircleCheck, CircleCheckFilled } from '@element-plus/icons-vue'
import type { ImageRecord } from '../types'

const props = defineProps<{
  images: ImageRecord[]
  loading: boolean
  selectMode?: boolean
  selectedIds?: Set<number>
}>()

const emit = defineEmits<{
  'click-image': [image: ImageRecord]
  'toggle-select': [imageId: number]
}>()

const isSelected = (id: number) => props.selectedIds?.has(id) ?? false

const handleClick = (img: ImageRecord) => {
  if (props.selectMode) {
    emit('toggle-select', img.id)
  } else {
    emit('click-image', img)
  }
}

const toggleSelect = (id: number) => {
  emit('toggle-select', id)
}

const fileName = (path: string) => {
  const parts = path.split('/')
  return parts[parts.length - 1] || path
}

const tagType = (label: string): 'success' | 'danger' | 'info' => {
  if (label === 'OK') return 'success'
  if (label === 'NG') return 'danger'
  return 'info'
}

const onImageError = (e: Event) => {
  const img = e.target as HTMLImageElement
  img.style.display = 'none'
  const parent = img.parentElement
  if (parent) {
    parent.classList.add('image-error')
    parent.innerHTML = '<span style="color:#c0c4cc;font-size:12px;">加载失败</span>'
  }
}
</script>

<style scoped>
.image-grid {
  margin-top: 12px;
}
.image-card {
  cursor: pointer;
  margin-bottom: 12px;
  transition: transform 0.15s, box-shadow 0.3s;
  position: relative;
}
.image-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
}
.image-card--selected {
  border: 2px solid #409EFF;
  box-shadow: 0 0 8px rgba(64, 158, 255, 0.25);
}
.image-checkbox {
  position: absolute;
  top: 6px;
  right: 6px;
  z-index: 2;
  cursor: pointer;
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
.image-info {
  margin-top: 8px;
  text-align: center;
}
.image-filename {
  font-size: 12px;
  color: #909399;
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
