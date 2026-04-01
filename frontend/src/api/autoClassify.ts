import api from './index'

export const analyzeDirectory = (data: {
  directory: string
  recursive?: boolean
  params?: Record<string, unknown>
}, timeout?: number) =>
  api.post('/auto-classify/analyze', data, { timeout: timeout || 600000 }).then((r) => r.data)

export const getTaskImages = (taskId: string, params: {
  category_id?: number
  label?: string
  skip?: number
  limit?: number
}) =>
  api.get(`/auto-classify/task/${taskId}/images`, { params }).then((r) => r.data)

export const relabelImages = (data: {
  task_id: string
  images: Array<{ path: string; category_id: number; label: string }>
}) =>
  api.post('/auto-classify/relabel', data).then((r) => r.data)

export const confirmClassification = (data: {
  task_id: string
  categories: Array<{ id: number; name: string; type: string }>
}) =>
  api.post('/auto-classify/confirm', data).then((r) => r.data)

// 历史记录
export const getHistory = () =>
  api.get('/auto-classify/history').then((r) => r.data)

export const getHistoryTask = (taskId: string) =>
  api.get(`/auto-classify/history/${taskId}`).then((r) => r.data)

export const deleteHistoryTask = (taskId: string) =>
  api.delete(`/auto-classify/history/${taskId}`).then((r) => r.data)
