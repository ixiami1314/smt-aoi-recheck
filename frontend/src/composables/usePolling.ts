import { ref, onUnmounted } from 'vue'

export function usePolling(fetchFn: () => Promise<void>, intervalMs = 3000) {
  const polling = ref(false)
  let timer: ReturnType<typeof setInterval> | null = null

  const start = () => {
    if (timer) return
    polling.value = true
    timer = setInterval(async () => {
      await fetchFn()
    }, intervalMs)
    // Immediate first call
    fetchFn()
  }

  const stop = () => {
    if (timer) {
      clearInterval(timer)
      timer = null
    }
    polling.value = false
  }

  onUnmounted(stop)

  return { polling, start, stop }
}
