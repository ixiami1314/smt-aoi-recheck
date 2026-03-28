<template>
  <div class="model-list">
    <div class="header">
      <h2>模型列表</h2>
      <el-button type="primary" @click="showCreateDialog = true">创建模型</el-button>
    </div>

    <el-table :data="models" v-loading="loading" stripe>
      <el-table-column prop="name" label="名称" />
      <el-table-column label="类型">
        <template #default="{ row }">
          {{ row.type === 'point' ? '点位' : '部件' }}
        </template>
      </el-table-column>
      <el-table-column label="活跃版本ID">
        <template #default="{ row }">
          {{ row.active_version_id ?? '无' }}
        </template>
      </el-table-column>
      <el-table-column label="创建时间">
        <template #default="{ row }">
          {{ row.created_at }}
        </template>
      </el-table-column>
      <el-table-column label="操作" width="180">
        <template #default="{ row }">
          <el-button link type="primary" @click="router.push(`/models/${row.id}`)">查看</el-button>
          <el-popconfirm title="确认删除该模型？" @confirm="handleDelete(row.id)">
            <template #reference>
              <el-button link type="danger">删除</el-button>
            </template>
          </el-popconfirm>
        </template>
      </el-table-column>
    </el-table>

    <el-dialog v-model="showCreateDialog" title="创建模型" width="420px">
      <el-form :model="createForm" label-width="80px">
        <el-form-item label="名称">
          <el-input v-model="createForm.name" placeholder="请输入模型名称" />
        </el-form-item>
        <el-form-item label="类型">
          <el-select v-model="createForm.type" placeholder="请选择类型" style="width: 100%">
            <el-option label="点位" value="point" />
            <el-option label="部件" value="part" />
          </el-select>
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="showCreateDialog = false">取消</el-button>
        <el-button type="primary" :loading="creating" @click="handleCreate">确定</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { getModels, createModel, deleteModel } from '../api/models'
import type { Model, ModelCreate } from '../types'

const router = useRouter()

const models = ref<Model[]>([])
const loading = ref(false)

const showCreateDialog = ref(false)
const creating = ref(false)
const createForm = ref<ModelCreate>({ name: '', type: 'point' })

const fetchModels = async () => {
  loading.value = true
  try {
    models.value = await getModels()
  } catch {
    ElMessage.error('获取模型列表失败')
  } finally {
    loading.value = false
  }
}

const handleCreate = async () => {
  if (!createForm.value.name.trim()) {
    ElMessage.warning('请输入模型名称')
    return
  }
  creating.value = true
  try {
    await createModel(createForm.value)
    ElMessage.success('创建成功')
    showCreateDialog.value = false
    createForm.value = { name: '', type: 'point' }
    await fetchModels()
  } catch {
    ElMessage.error('创建模型失败')
  } finally {
    creating.value = false
  }
}

const handleDelete = async (id: number) => {
  try {
    await deleteModel(id)
    ElMessage.success('删除成功')
    await fetchModels()
  } catch {
    ElMessage.error('删除模型失败')
  }
}

onMounted(() => {
  fetchModels()
})
</script>

<style scoped>
.model-list {
  padding: 20px;
}
.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 16px;
}
</style>
