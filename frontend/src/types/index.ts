// 模型
export interface Model {
  id: number
  name: string
  type: 'point' | 'part'
  model_type: string // "classification" | "detection"
  classes?: string[]
  description?: string
  active_version_id: number | null
  created_at: string
  updated_at?: string
}

export interface ModelCreate {
  name: string
  type: 'point' | 'part'
  model_type?: string // "classification" | "detection", default "classification"
  classes?: string[]
  description?: string
}

// 版本
export interface ModelVersion {
  id: number
  model_id: number
  version: number
  status: 'training' | 'completed' | 'failed'
  file_path: string | null
  metrics: Record<string, unknown> | null
  is_loaded: boolean
  trained_at: string | null
  created_at: string
}

// 特征分布
export interface ClusterMetric {
  type: 'OK' | 'NG'
  cluster_id: number
  sample_count: number
  compactness: number
  avg_intra_similarity: number
}

export interface DistributionData {
  health_score: number
  silhouette_score: number
  ok_compactness: number
  total_samples: number
  ok_count: number
  ng_count: number
  ok_cluster_count?: number
  ng_cluster_count?: number
  cluster_metrics?: ClusterMetric[]
  tsne_x: number[]
  tsne_y: number[]
  tsne_labels: string[]
  tsne_clusters?: string[]
}

// 图片
export interface ImageRecord {
  id: number
  model_id: number
  file_path: string
  label: 'OK' | 'NG' | 'NA'
  batch_id: string
  is_deleted?: boolean
  created_at: string
}

export interface ImageImportRequest {
  model_id: number
  batch_id: string
  images: { path: string; label: 'OK' | 'NG' | 'NA' }[]
}

export interface ImageStats {
  total: number
  ok_count: number
  ng_count: number
  na_count: number
}

// 训练
export interface TrainStartRequest {
  model_id: number
  batch_ids: string[]
  epochs?: number
  batch_size?: number
}

export interface TrainTask {
  task_id: string
  model_id: number
  target_version: number
  status: 'pending' | 'running' | 'completed' | 'failed' | 'stopped'
  progress: number
  error_message: string | null
  created_at: string | null
  started_at: string | null
  completed_at: string | null
}

// 推理
export interface PredictRequest {
  model_id: number
  image_path: string
  mode?: 'yolo' | 'prototype'
  ok_threshold?: number
  ng_threshold?: number
}

export interface PredictResult {
  image?: string
  prediction: 'OK' | 'NG'
  confidence: number
  probabilities?: { OK: number; NG: number }
  model_id?: number
  model_name?: string
  version?: number
  inference_time_ms?: number
  total_time_ms?: number
  error?: string
}

export interface BatchPredictResponse {
  total: number
  success: number
  duration_ms: number
  results: PredictResult[]
}

// 相似度
export interface SimilaritySearchResult {
  image: ImageRecord
  similarity: number
}

// 原型
export interface PrototypeTrainRequest {
  model_id: number
  batch_ids: string[]
  params?: {
    eps?: number
    min_samples?: number
    min_cluster_ratio?: number
  }
}

export interface Prototype {
  id: number
  model_id: number
  prototype_type: 'OK' | 'NG'
  cluster_id: number
  sample_count: number
  representative_image_id: number | null
  source_batches: string[]
  compactness?: number
  avg_intra_similarity?: number
  spread?: number
}

// 系统
export interface GpuInfo {
  name: string
  memory_total: number
  memory_used: number
  memory_free: number
  utilization: number
}

export interface SystemInfo {
  python_version: string
  torch_version: string
  cuda_available: boolean
  gpu_count: number
}

// 自动分类
export interface AutoClassifyCategory {
  id: number
  name: string
  sample_count: number
  ok_count: number
  ng_count: number
  representative_images: string[]
  compactness: number
  avg_intra_similarity: number
}

export interface AutoClassifyImage {
  path: string
  filename: string
  category_id: number
  label: 'OK' | 'NG'
  confidence: number
  distance_to_centroid: number
}

export interface AutoClassifyResult {
  task_id: string
  total_images: number
  total_categories: number
  categories: AutoClassifyCategory[]
  images: AutoClassifyImage[]
  tsne_x: number[]
  tsne_y: number[]
  tsne_categories: number[]
  tsne_labels: string[]
  duration_ms: number
}
