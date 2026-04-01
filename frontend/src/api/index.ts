import axios from 'axios'
import { ElMessage } from 'element-plus'

const api = axios.create({
  baseURL: '/api',
  timeout: 30000,
})

api.interceptors.response.use(
  (res) => res,
  (err) => {
    // 兼容新旧错误格式：新格式 {"error": {"message": "..."}} 或旧格式 {"detail": "..."}
    const data = err.response?.data
    const msg = data?.error?.message || data?.detail || err.message || '请求失败'
    ElMessage.error(msg)
    return Promise.reject(err)
  }
)

export default api
