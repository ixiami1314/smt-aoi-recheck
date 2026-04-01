import api from './index'
import type { GpuInfo, SystemInfo } from '../types'

export const getGpuInfo = () => api.get<GpuInfo>('/system/gpu').then((r) => r.data)
export const getSystemInfo = () => api.get<SystemInfo>('/system/info').then((r) => r.data)
export const getHealth = () => api.get('/system/health').then((r) => r.data)
