import api from './index'
import type { Model, ModelCreate } from '../types'

export const getModels = () => api.get<Model[]>('/models').then((r) => r.data)
export const getModel = (id: number) => api.get<Model>(`/models/${id}`).then((r) => r.data)
export const createModel = (data: ModelCreate) => api.post<Model>('/models', data).then((r) => r.data)
export const deleteModel = (id: number) => api.delete(`/models/${id}`).then((r) => r.data)
