import { createRouter, createWebHistory } from 'vue-router'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', redirect: '/dashboard' },
    { path: '/dashboard', name: 'Dashboard', component: () => import('../views/Dashboard.vue') },
    { path: '/models', name: 'ModelList', component: () => import('../views/ModelList.vue') },
    { path: '/models/:id', name: 'ModelDetail', component: () => import('../views/ModelDetail.vue') },
    { path: '/auto-classify', name: 'AutoClassify', component: () => import('../views/AutoClassify.vue') },
    { path: '/system', name: 'SystemMonitor', component: () => import('../views/SystemMonitor.vue') },
  ],
})

export default router
