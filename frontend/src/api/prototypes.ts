import api from './index'
import type { PrototypeTrainRequest } from '../types'

export const trainPrototypes = (data: PrototypeTrainRequest) =>
  api.post('/prototypes/train', data).then((r) => r.data)

export const getPrototypes = (modelId: number) =>
  api.get('/prototypes', { params: { model_id: modelId } }).then((r) => r.data)

export const deletePrototype = (id: number) =>
  api.delete(`/prototypes/${id}`).then((r) => r.data)

export const clearPrototypes = (modelId: number) =>
  api.delete('/prototypes', { params: { model_id: modelId } }).then((r) => r.data)
