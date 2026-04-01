<template>
  <div class="model-list">
    <div class="header">
      <h2>
        <el-icon style="margin-right: 8px; color: #1b2a4a; vertical-align: middle;"><Box /></el-icon>
        模型列表
      </h2>
      <el-button type="primary" @click="showCreateDialog = true">
        <el-icon style="margin-right: 4px"><Plus /></el-icon>
        创建模型
      </el-button>
    </div>

    <el-table :data="models" v-loading="loading" stripe>
      <el-table-column prop="name" label="名称" />
      <el-table-column label="类型">
        <template #default="{ row }">
          <el-tag :type="row.type === 'point' ? '' : 'success'" size="small" effect="plain">
            {{ row.type === 'point' ? '点位' : '部件' }}
          </el-tag>
        </template>
      </el-table-column>
      <el-table-column label="模型类型">
        <template #default="{ row }">
          <el-tag :type="row.model_type === 'detection' ? 'warning' : 'primary'" size="small" effect="plain">
            {{ row.model_type === 'detection' ? '检测' : '分类' }}
          </el-tag>
        </template>
      </el-table-column>
      <el-table-column label="活跃版本ID">
        <template #default="{ row }">
          <span v-if="row.active_version_id" style="color: #1b2a4a">v{{ row.active_version_id }}</span>
          <span v-else style="color: #c0c4cc">无</span>
        </template>
      </el-table-column>
      <el-table-column label="创建时间">
        <template #default="{ row }">
          {{ row.created_at }}
        </template>
      </el-table-column>
      <el-table-column label="操作" width="180">
        <template #default="{ row }">
          <el-button link type="primary" @click="router.push(`/models/${row.id}`)">
            <el-icon style="margin-right: 2px"><View /></el-icon>查看
          </el-button>
          <el-popconfirm title="确认删除该模型？" @confirm="handleDelete(row.id)">
            <template #reference>
              <el-button link type="danger">
                <el-icon style="margin-right: 2px"><Delete /></el-icon>删除
              </el-button>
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
        <el-form-item label="模型类型">
          <el-select v-model="createForm.model_type" placeholder="请选择模型类型" style="width: 100%">
            <el-option label="分类" value="classification" />
            <el-option label="检测" value="detection" />
          </el-select>
        </el-form-item>
        <el-form-item label="描述">
          <el-input v-model="createForm.description" placeholder="可选，模型描述" />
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
const createForm = ref<ModelCreate>({ name: '', type: 'point', model_type: 'classification', description: '' })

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
    createForm.value = { name: '', type: 'point', model_type: 'classification', description: '' }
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
.header h2 {
  display: flex;
  align-items: center;
  font-size: 18px;
  font-weight: 600;
  color: #303133;
  margin: 0;
}
</style>
