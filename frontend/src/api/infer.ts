import api from './index'
import type { PredictRequest, PredictResult, BatchPredictResponse } from '../types'

export const predict = (data: PredictRequest) =>
  api.post<PredictResult>('/infer/predict', data).then((r) => r.data)

export const batchPredict = (data: {
  model_id: number
  image_paths: string[]
  mode?: 'yolo' | 'prototype'
}, timeout?: number) =>
  api.post<BatchPredictResponse>('/infer/batch', data, timeout ? { timeout } : undefined).then((r) => r.data)

export const getInferStatus = (modelId: number) =>
  api.get(`/infer/status/${modelId}`).then((r) => r.data)
