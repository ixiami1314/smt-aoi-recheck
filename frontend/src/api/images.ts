import api from './index'
import type { ImageRecord, ImageImportRequest, ImageStats } from '../types'

export interface ImageListResponse {
  total: number
  items: ImageRecord[]
}

export const getImages = (params: {
  model_id?: number
  label?: string
  batch_id?: string
  skip?: number
  limit?: number
}) => api.get<ImageListResponse>('/images', { params }).then((r) => r.data)

export const getImageStats = (modelId: number) =>
  api.get<ImageStats>(`/images/stats/${modelId}`).then((r) => r.data)

export const getBatches = (modelId: number) =>
  api.get<{ model_id: number; batches: string[] }>(`/images/batches/${modelId}`).then((r) => r.data)

export const importImages = (data: ImageImportRequest) =>
  api.post('/images/import', data).then((r) => r.data)

export const importFromDirectory = (data: { model_id: number; batch_id: string; directory: string; recursive?: boolean }) =>
  api.post('/images/import/directory', data).then((r) => r.data)

export const updateImageLabel = (id: number, label: string) =>
  api.patch(`/images/${id}`, { label }).then((r) => r.data)

export const deleteImage = (id: number) =>
  api.delete(`/images/${id}`).then((r) => r.data)

export const softDeleteImage = (id: number) =>
  api.patch(`/images/${id}/soft-delete`).then((r) => r.data)

export const restoreImage = (id: number) =>
  api.patch(`/images/${id}/restore`).then((r) => r.data)

export const batchSoftDelete = (imageIds: number[]) =>
  api.post('/images/batch/soft-delete', { image_ids: imageIds }).then((r) => r.data)

export interface ClassifyDatasetResult {
  total: number
  success: number
  correct: number
  accuracy: number
  mode: string
  duration_ms: number
  results: {
    image_id: number
    file_path: string
    prediction: string
    confidence: number
    actual: string
    is_correct: boolean
  }[]
}

export const classifyDataset = (modelId: number, mode: 'yolo' | 'prototype', timeout?: number) =>
  api.post<ClassifyDatasetResult>(`/images/classify/${modelId}`, { mode }, timeout ? { timeout } : undefined).then((r) => r.data)
