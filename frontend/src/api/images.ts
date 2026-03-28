import api from './index'
import type { ImageRecord, ImageImportRequest, ImageStats } from '../types'

export const getImages = (params: {
  model_id?: number
  label?: string
  batch_id?: string
  skip?: number
  limit?: number
}) => api.get<ImageRecord[]>('/images', { params }).then((r) => r.data)

export const getImageStats = (modelId: number) =>
  api.get<ImageStats>(`/images/stats/${modelId}`).then((r) => r.data)

export const getBatches = (modelId: number) =>
  api.get<{ model_id: number; batches: string[] }>(`/images/batches/${modelId}`).then((r) => r.data)

export const importImages = (data: ImageImportRequest) =>
  api.post('/images/import', data).then((r) => r.data)

export const updateImageLabel = (id: number, label: string) =>
  api.patch(`/images/${id}`, { label }).then((r) => r.data)

export const deleteImage = (id: number) =>
  api.delete(`/images/${id}`).then((r) => r.data)
