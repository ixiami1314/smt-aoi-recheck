import api from './index'

export const extractFeatures = (modelId: number) =>
  api.post('/similarity/extract', { model_id: modelId }).then((r) => r.data)

export const searchSimilar = (imageId: number, topK = 10) =>
  api.post('/similarity/search', { image_id: imageId, top_k: topK }).then((r) => r.data)

export const compareImages = (id1: number, id2: number) =>
  api.post('/similarity/compare', { image_id_1: id1, image_id_2: id2 }).then((r) => r.data)
