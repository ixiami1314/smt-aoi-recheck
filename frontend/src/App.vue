<template>
  <el-container class="app-container">
    <el-aside width="200px" class="app-aside">
      <div class="logo">
        <el-icon :size="22" style="margin-right: 6px"><Cpu /></el-icon>
        <span>AOI 复检系统</span>
      </div>
      <el-menu
        :default-active="route.path"
        router
        background-color="#1b2a4a"
        text-color="#b0bec5"
        active-text-color="#ffffff"
      >
        <el-menu-item index="/dashboard">
          <el-icon><Monitor /></el-icon>
          <span>仪表盘</span>
        </el-menu-item>
        <el-menu-item index="/models">
          <el-icon><Grid /></el-icon>
          <span>模型管理</span>
        </el-menu-item>
        <el-menu-item index="/auto-classify">
          <el-icon><FolderOpened /></el-icon>
          <span>自动分类</span>
        </el-menu-item>
        <el-menu-item index="/system">
          <el-icon><Setting /></el-icon>
          <span>系统监控</span>
        </el-menu-item>
      </el-menu>
    </el-aside>
    <el-container>
      <el-header class="app-header">
        <span class="page-title">{{ currentTitle }}</span>
      </el-header>
      <el-main class="app-main">
        <router-view />
      </el-main>
    </el-container>
  </el-container>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { useRoute } from 'vue-router'

const route = useRoute()

const titleMap: Record<string, string> = {
  '/dashboard': '仪表盘',
  '/models': '模型管理',
  '/auto-classify': '自动分类',
  '/system': '系统监控',
}

const currentTitle = computed(() => {
  if (route.path.startsWith('/models/') && route.name === 'ModelDetail') {
    return '模型详情'
  }
  return titleMap[route.path] || 'AOI 复检系统'
})
</script>

<style>
/* ========== Industrial Light Theme ========== */
* { margin: 0; padding: 0; box-sizing: border-box; }
html, body, #app { height: 100%; background: #f0f2f5; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }

/* App layout */
.app-container { height: 100vh; }
.app-aside {
  background: #1b2a4a;
  overflow-y: auto;
  border-right: none;
  box-shadow: 2px 0 8px rgba(0, 0, 0, 0.15);
}
.logo {
  color: #ffffff;
  text-align: center;
  padding: 20px 12px;
  font-size: 16px;
  font-weight: bold;
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
  display: flex;
  align-items: center;
  justify-content: center;
  letter-spacing: 1px;
}
.app-header {
  background: #ffffff;
  border-bottom: 1px solid #e4e7ed;
  display: flex;
  align-items: center;
  height: 50px;
  padding: 0 20px;
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.06);
}
.page-title {
  font-size: 15px;
  font-weight: 600;
  color: #303133;
}
.app-main {
  background: #f0f2f5;
  padding: 20px;
  overflow-y: auto;
}

/* ========== Element Plus Light Theme Overrides ========== */

/* Card */
.el-card {
  background: #ffffff !important;
  border-color: #e4e7ed !important;
  color: #303133;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06) !important;
  border-radius: 8px !important;
}
.el-card__header {
  border-bottom-color: #ebeef5 !important;
  color: #303133;
}

/* Table */
.el-table {
  background: #ffffff !important;
  color: #606266 !important;
}
.el-table tr {
  background: #ffffff !important;
}
.el-table--striped .el-table__body tr.el-table__row--striped td.el-table__cell {
  background: #fafafa !important;
}
.el-table th.el-table__cell {
  background: #f5f7fa !important;
  color: #909399 !important;
  border-bottom-color: #ebeef5 !important;
}
.el-table td.el-table__cell {
  border-bottom-color: #ebeef5 !important;
}
.el-table__body tr:hover > td.el-table__cell {
  background: #ecf5ff !important;
}
.el-table__empty-text {
  color: #909399 !important;
}
.el-table--border .el-table__cell {
  border-color: #ebeef5 !important;
}
.el-table--border::after,
.el-table--group::after,
.el-table::before {
  background-color: #ebeef5 !important;
}

/* Descriptions */
.el-descriptions {
  color: #303133;
}
.el-descriptions__label {
  color: #909399 !important;
}
.el-descriptions__content {
  color: #303133 !important;
}
.el-descriptions__body {
  background: transparent !important;
  color: #303133;
}
.el-descriptions .el-descriptions__cell {
  border-color: #ebeef5 !important;
}
.el-descriptions--border .el-descriptions__body {
  background: transparent;
}

/* Tabs */
.el-tabs__item {
  color: #909399 !important;
}
.el-tabs__item.is-active {
  color: #1b2a4a !important;
}
.el-tabs__item:hover {
  color: #303133 !important;
}
.el-tabs__nav-wrap::after {
  background-color: #e4e7ed !important;
}
.el-tabs__active-bar {
  background-color: #1b2a4a !important;
}

/* Form elements */
.el-input__wrapper,
.el-textarea__inner {
  background: #ffffff !important;
  border-color: #dcdfe6 !important;
  box-shadow: none !important;
  color: #303133 !important;
}
.el-input__inner {
  color: #303133 !important;
}
.el-form-item__label {
  color: #606266 !important;
}

/* Select dropdown */
.el-select .el-input__wrapper {
  background: #ffffff !important;
}

/* Dialog */
.el-dialog {
  background: #ffffff !important;
  border: 1px solid #e4e7ed;
  border-radius: 8px;
}
.el-dialog__title {
  color: #303133 !important;
}
.el-dialog__header {
  border-bottom: 1px solid #ebeef5;
}

/* Tag */
.el-tag--info {
  background: #f4f4f5 !important;
  border-color: #e9e9eb !important;
  color: #909399 !important;
}
.el-tag--success {
  background: #f0f9eb !important;
  border-color: #c2e7b0 !important;
  color: #67C23A !important;
}
.el-tag--danger {
  background: #fef0f0 !important;
  border-color: #fbc4c4 !important;
  color: #F56C6C !important;
}
.el-tag--warning {
  background: #fdf6ec !important;
  border-color: #f5dab1 !important;
  color: #E6A23C !important;
}

/* Buttons */
.el-button--primary {
  background: #1b2a4a !important;
  border-color: #1b2a4a !important;
}
.el-button--primary:hover {
  background: #253d6b !important;
  border-color: #253d6b !important;
}
.el-button--success {
  background: #67C23A !important;
  border-color: #67C23A !important;
}
.el-button--success:hover {
  background: #85ce61 !important;
  border-color: #85ce61 !important;
}
.el-button--danger {
  background: #F56C6C !important;
  border-color: #F56C6C !important;
}
.el-button--danger:hover {
  background: #f78989 !important;
  border-color: #f78989 !important;
}

/* Progress bar */
.el-progress-bar__outer {
  background: #ebeef5 !important;
}

/* Divider */
.el-divider {
  border-color: #dcdfe6 !important;
}
.el-divider__text {
  background: #f0f2f5 !important;
  color: #909399 !important;
}

/* Skeleton */
.el-skeleton__item {
  background: #e4e7ed !important;
}

/* Pagination */
.el-pagination {
  --el-pagination-bg-color: #ffffff;
  --el-pagination-text-color: #606266;
  --el-pagination-button-disabled-color: #c0c4cc;
}
.el-pagination .btn-prev,
.el-pagination .btn-next,
.el-pagination .el-pager li {
  background: #ffffff !important;
  color: #606266 !important;
}
.el-pagination .el-pager li.is-active {
  color: #1b2a4a !important;
}
.el-pagination .btn-prev:hover,
.el-pagination .btn-next:hover,
.el-pagination .el-pager li:hover {
  color: #1b2a4a !important;
}

/* Page header */
.el-page-header__left .el-page-header__back {
  color: #606266 !important;
}
.el-page-header__content {
  color: #303133 !important;
}

/* Radio button group */
.el-radio-button__inner {
  background: #ffffff !important;
  border-color: #dcdfe6 !important;
  color: #606266 !important;
}
.el-radio-button__original-radio:checked + .el-radio-button__inner {
  background: #1b2a4a !important;
  border-color: #1b2a4a !important;
  color: #ffffff !important;
}

/* Checkbox */
.el-checkbox__label {
  color: #606266 !important;
}
.el-checkbox__inner {
  background: #ffffff !important;
  border-color: #dcdfe6 !important;
}

/* Empty state */
.el-empty__description p {
  color: #909399 !important;
}

/* Popconfirm */
.el-popconfirm__main {
  color: #303133 !important;
}

/* Text */
.el-text {
  color: #303133 !important;
}

/* Result */
.el-result__title p {
  color: #303133 !important;
}
.el-result__subtitle p {
  color: #909399 !important;
}

/* Popover / Tooltip */
.el-popover.el-popper,
.el-tooltip__popper {
  background: #ffffff !important;
  border: 1px solid #e4e7ed !important;
  color: #303133 !important;
}

/* Menu hover */
.el-menu-item:hover {
  background: rgba(255, 255, 255, 0.08) !important;
}
.el-menu-item.is-active {
  background: rgba(255, 255, 255, 0.12) !important;
}

/* Scrollbar */
::-webkit-scrollbar {
  width: 6px;
  height: 6px;
}
::-webkit-scrollbar-track {
  background: #f0f2f5;
}
::-webkit-scrollbar-thumb {
  background: #c0c4cc;
  border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover {
  background: #909399;
}
</style>
