import api from './index'
import type { TrainStartRequest, TrainTask } from '../types'

export const startTraining = (data: TrainStartRequest) =>
  api.post<{ task_id: string; message: string }>('/train/start', data).then((r) => r.data)

export const getTrainStatus = (taskId: string) =>
  api.get<TrainTask>(`/train/status/${taskId}`).then((r) => r.data)

export const stopTraining = (taskId: string) =>
  api.post(`/train/stop/${taskId}`).then((r) => r.data)

export const getTrainTasks = (params?: { model_id?: number; status?: string; limit?: number }) =>
  api.get<TrainTask[]>('/train/tasks', { params }).then((r) => r.data)
