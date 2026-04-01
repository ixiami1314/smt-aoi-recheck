import api from './index'
import type { ModelVersion, DistributionData } from '../types'

export const getVersions = (modelId: number) =>
  api.get<ModelVersion[]>('/versions', { params: { model_id: modelId } }).then((r) => r.data)

export const getVersion = (versionId: number) =>
  api.get<ModelVersion>(`/versions/${versionId}`).then((r) => r.data)

export const getDistribution = (versionId: number) =>
  api.get<DistributionData>(`/versions/${versionId}/distribution`).then((r) => r.data)

export const analyzeDistribution = (versionId: number) =>
  api.post(`/versions/${versionId}/distribution/analyze`).then((r) => r.data)

export const loadVersion = (versionId: number) =>
  api.post(`/versions/${versionId}/load`).then((r) => r.data)

export const activateVersion = (versionId: number) =>
  api.post(`/versions/${versionId}/activate`).then((r) => r.data)

export const unloadVersion = (versionId: number) =>
  api.post(`/versions/${versionId}/unload`).then((r) => r.data)

export const deleteVersion = (versionId: number) =>
  api.delete(`/versions/${versionId}`).then((r) => r.data)
