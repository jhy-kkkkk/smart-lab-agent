<template>
  <div>
    <el-card>
      <template #header>
        <div style="display: flex; justify-content: space-between; align-items: center; gap: 12px">
          <div style="display: flex; align-items: center; gap: 10px">
            <span style="font-size: 16px; font-weight: bold">AI 智能预约规划助手</span>
            <el-tag size="small" type="info" effect="plain">会话 {{ sessionId.slice(0, 12) }}</el-tag>
            <el-tag
              v-if="contextMetrics && contextMetrics.compression_ratio > 0"
              size="small"
              type="success"
              effect="light"
            >
              三级压缩 -{{ Math.round(contextMetrics.compression_ratio * 100) }}% ({{
                contextMetrics.est_compressed_tokens
              }}/{{ contextMetrics.est_raw_tokens }} tok)
            </el-tag>
          </div>
          <div style="display: flex; gap: 8px">
            <el-button size="small" @click="openMemoryDrawer">我的画像记忆</el-button>
            <el-button size="small" type="warning" plain @click="handleNewSession">新建会话</el-button>
          </div>
        </div>
      </template>

      <!-- 结构化多轮槽位状态栏（L3 真相锚点可视化） -->
      <div
        v-if="slotState && slotState.stage !== 'IDLE'"
        style="
          margin-bottom: 10px;
          padding: 8px 12px;
          background: #f4f8ff;
          border: 1px solid #d9ecff;
          border-radius: 6px;
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 8px;
          font-size: 12px;
        "
      >
        <el-tag :type="stageTagType(slotState.stage)" size="small">
          {{ stageLabel(slotState.stage) }} · v{{ slotState.slot_version }}
        </el-tag>
        <span v-if="slotState.lab_name"><b>实验室：</b>{{ slotState.lab_name }}</span>
        <span v-if="slotState.equipment_name"><b>设备：</b>{{ slotState.equipment_name }}</span>
        <span v-if="slotState.date"><b>日期：</b>{{ slotState.date }}</span>
        <span v-if="slotState.start_time && slotState.end_time">
          <b>时段：</b>{{ slotState.start_time }}-{{ slotState.end_time }}
        </span>
        <span><b>人数：</b>{{ slotState.attendees }}人</span>
        <el-button
          v-if="slotState.stage === 'AWAITING_CONFIRM'"
          size="small"
          type="primary"
          style="margin-left: auto"
          :disabled="loading"
          @click="quickSend('确认预约')"
        >
          一键确认预约
        </el-button>
      </div>

      <!-- 对话记录 -->
      <div
        ref="listRef"
        style="
          height: 460px;
          overflow-y: auto;
          padding: 10px 6px;
          background-color: #fafafa;
          border-radius: 6px;
        "
      >
        <div
          v-for="(item, index) in messages"
          :key="index"
          :style="{
            display: 'flex',
            justifyContent: item.role === 'user' ? 'flex-end' : 'flex-start',
            marginBottom: '12px'
          }"
        >
          <div
            :style="{
              maxWidth: '78%',
              padding: '10px 14px',
              borderRadius: '8px',
              backgroundColor: item.role === 'user' ? '#409eff' : '#fff',
              color: item.role === 'user' ? '#fff' : '#333',
              lineHeight: '1.6',
              boxShadow: '0 1px 2px rgba(0, 0, 0, 0.06)'
            }"
          >
            <div
              v-if="item.role === 'assistant' && item.status"
              style="margin-bottom: 6px; font-size: 12px; color: #909399"
            >
              {{ item.status }}
            </div>

            <div
              v-if="item.role === 'assistant' && item.steps?.length"
              style="margin-bottom: 8px; font-size: 12px; color: #909399; line-height: 1.5"
            >
              <div v-for="(step, i) in item.steps" :key="i">· {{ step }}</div>
            </div>

            <!-- 长期记忆捕获提示 -->
            <div
              v-if="item.role === 'assistant' && item.memoryNotes?.length"
              style="margin-bottom: 8px; display: flex; flex-wrap: wrap; gap: 4px"
            >
              <el-tag
                v-for="(m, mi) in item.memoryNotes"
                :key="mi"
                size="small"
                type="success"
                effect="plain"
              >
                已记住偏好：{{ m.key }}={{ m.value }}
              </el-tag>
            </div>

            <!-- Top-3 可直接点击的已核验替代方案卡片 -->
            <div
              v-if="item.role === 'assistant' && item.alternatives?.length"
              style="
                margin-bottom: 10px;
                padding: 8px 10px;
                background: #fdf6ec;
                border: 1px solid #f5dab1;
                border-radius: 6px;
              "
            >
              <div style="font-size: 12px; color: #b88230; margin-bottom: 6px; font-weight: bold">
                硬约束冲突消解 · 有界规划 {{ item.planMeta?.rounds_used || 1 }} 轮{{
                  item.planMeta?.early_stopped ? '（首轮早停）' : ''
                }} · Top-{{ item.alternatives.length }} 可执行方案
              </div>
              <div style="display: flex; flex-direction: column; gap: 6px">
                <div
                  v-for="alt in item.alternatives"
                  :key="alt.option_id"
                  style="
                    padding: 8px 10px;
                    background: #fff;
                    border: 1px solid #ebeef5;
                    border-radius: 6px;
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    gap: 8px;
                  "
                >
                  <div style="font-size: 12px; color: #303133">
                    <div>
                      <b>方案 {{ alt.option_id }}</b>
                      <el-tag size="small" type="success" style="margin-left: 6px">
                        匹配 {{ alt.score }}
                      </el-tag>
                      <span style="margin-left: 6px">
                        {{ alt.lab_name }}{{ alt.equipment_name ? ` - ${alt.equipment_name}` : '（整间）' }}
                      </span>
                    </div>
                    <div style="color: #606266; margin-top: 2px">
                      {{ alt.date }} {{ alt.start_time }}-{{ alt.end_time }} · {{ alt.attendees }}人 ｜
                      {{ alt.explanation }}
                    </div>
                  </div>
                  <el-button
                    size="small"
                    type="primary"
                    plain
                    :disabled="loading"
                    @click="quickSend(`选方案${alt.option_id}`)"
                  >
                    选用
                  </el-button>
                </div>
              </div>
            </div>

            <div class="markdown-body" v-html="parseMarkdown(item.content)"></div>
          </div>
        </div>
      </div>

      <div style="margin-top: 12px; display: flex; gap: 8px; align-items: flex-end">
        <el-input
          v-model="input"
          type="textarea"
          :rows="2"
          placeholder="可咨询安全规章/SOP手册（强制条款引用），或说「预约明天下午2点人工智能实验室RTX4090，3人」..."
          @keydown.enter.exact.prevent="handleSend"
          @keydown.enter.shift.stop
        ></el-input>
        <el-button type="primary" @click="handleSend" :loading="loading">发送</el-button>
      </div>
    </el-card>

    <!-- 长期用户画像记忆抽屉 -->
    <el-drawer v-model="memoryDrawerVisible" title="长期用户画像记忆与准入资质" size="420px">
      <div v-if="memoryProfile">
        <div style="margin-bottom: 12px; font-size: 13px; color: #606266">
          <div><b>用户：</b>{{ memoryProfile.user_name }}</div>
          <div v-if="memoryProfile.department"><b>院系/身份：</b>{{ memoryProfile.department }}</div>
          <div style="margin-top: 6px">
            <b>已获安全准入资质：</b>
            <el-tag
              v-for="c in memoryProfile.certifications"
              :key="c"
              size="small"
              type="success"
              style="margin: 2px 4px 2px 0"
            >
              {{ c }}
            </el-tag>
            <span v-if="!memoryProfile.certifications?.length" style="color: #909399">暂无专项资质</span>
          </div>
        </div>

        <el-divider content-position="left">长期偏好记忆（带时间衰减权重）</el-divider>
        <div v-if="memoryProfile.memories?.length" style="display: flex; flex-direction: column; gap: 8px">
          <el-card v-for="m in memoryProfile.memories" :key="m.memory_key" shadow="never" body-style="padding: 10px">
            <div style="display: flex; justify-content: space-between; align-items: center">
              <div>
                <el-tag size="small" type="info">{{ m.memory_type }}</el-tag>
                <b style="margin-left: 6px; font-size: 13px">{{ m.memory_key }}</b>
              </div>
              <el-button link type="danger" size="small" @click="handleDeleteMemory(m.memory_key)">
                删除
              </el-button>
            </div>
            <div style="margin-top: 6px; font-size: 13px; color: #303133">{{ m.memory_value }}</div>
            <div style="margin-top: 4px; font-size: 11px; color: #909399">
              有效权重：{{ m.effective_score }} · 命中 {{ m.hit_count }} 次 · 置信度 {{ m.confidence }}
            </div>
          </el-card>
        </div>
        <el-empty v-else description="暂无沉淀的长期偏好记忆" :image-size="60" />

        <div style="margin-top: 16px; text-align: right" v-if="memoryProfile.memories?.length">
          <el-button type="danger" plain size="small" @click="handleClearMemories">一键清空全部记忆</el-button>
        </div>
      </div>
    </el-drawer>
  </div>
</template>

<script setup>
import {
  chatStreamApi,
  clearMemoriesApi,
  deleteMemoryApi,
  getMemoriesApi,
  resetSessionStateApi
} from '@/api/ai'
import { ref, reactive, nextTick } from 'vue'
import { ElMessage } from 'element-plus'
import { marked } from 'marked'
import DOMPurify from 'dompurify'

const genSessionId = () => `sess_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`
const sessionId = ref(sessionStorage.getItem('lab_agent_session_id') || genSessionId())
sessionStorage.setItem('lab_agent_session_id', sessionId.value)

const welcomeMessage = () => ({
  role: 'assistant',
  content:
    '你好，我是智能实验室预约规划助手。支持：**多轮改期槽位状态机**、**冲突自动规划 Top-3 可执行替代方案**、**规章/SOP 强制条款引用与超纲拒答**以及**长期偏好记忆**。'
})

const messages = ref([welcomeMessage()])
const input = ref('')
const loading = ref(false)
const listRef = ref()
const slotState = ref(null)
const contextMetrics = ref(null)

const memoryDrawerVisible = ref(false)
const memoryProfile = ref(null)

const stageLabel = (stage) => {
  const map = {
    IDLE: '空闲',
    COLLECTING: '槽位收集中',
    CONFLICT_RESOLVED: '已规划替代方案',
    AWAITING_CONFIRM: '待二次确认',
    SUBMITTED: '已提交待审核'
  }
  return map[stage] || stage
}

const stageTagType = (stage) => {
  const map = {
    COLLECTING: 'info',
    CONFLICT_RESOLVED: 'warning',
    AWAITING_CONFIRM: 'primary',
    SUBMITTED: 'success'
  }
  return map[stage] || 'info'
}

const scrollToBottom = () => {
  nextTick(() => {
    const elem = listRef.value
    if (elem) elem.scrollTop = elem.scrollHeight
  })
}

const quickSend = (text) => {
  if (loading.value) return
  input.value = text
  handleSend()
}

const handleNewSession = async () => {
  try {
    await resetSessionStateApi(sessionId.value)
  } catch {
    // 忽略未创建会话的重置
  }
  sessionId.value = genSessionId()
  sessionStorage.setItem('lab_agent_session_id', sessionId.value)
  slotState.value = null
  contextMetrics.value = null
  messages.value = [welcomeMessage()]
  ElMessage.success('已开启新会话')
}

const openMemoryDrawer = async () => {
  memoryDrawerVisible.value = true
  try {
    const res = await getMemoriesApi()
    memoryProfile.value = res.data
  } catch (e) {
    ElMessage.error(e.message || '加载用户画像记忆失败')
  }
}

const handleDeleteMemory = async (key) => {
  await deleteMemoryApi(key)
  ElMessage.success('已删除该条记忆')
  openMemoryDrawer()
}

const handleClearMemories = async () => {
  await clearMemoriesApi()
  ElMessage.success('已清空全部长期偏好记忆')
  openMemoryDrawer()
}

const handleSend = async () => {
  const text = input.value.trim()
  if (!text || loading.value) return

  messages.value.push({ role: 'user', content: text })
  input.value = ''
  loading.value = true
  scrollToBottom()

  const assistant = reactive({
    role: 'assistant',
    content: '',
    status: '正在思考…',
    steps: [],
    alternatives: [],
    planMeta: null,
    memoryNotes: []
  })
  messages.value.push(assistant)

  const history = messages.value
    .filter((item) => item.role === 'user' || item.role === 'assistant')
    .slice(0, -1)
    .map(({ role, content }) => ({ role, content }))

  try {
    await chatStreamApi({ session_id: sessionId.value, messages: history }, (event) => {
      if (event.type === 'session' && event.session_id) {
        sessionId.value = event.session_id
        sessionStorage.setItem('lab_agent_session_id', sessionId.value)
      } else if (event.type === 'slot_state') {
        slotState.value = event.state
      } else if (event.type === 'context_metrics') {
        contextMetrics.value = event.metrics
      } else if (event.type === 'memory_updated') {
        assistant.memoryNotes = event.memories || []
      } else if (event.type === 'alternatives') {
        assistant.alternatives = event.alternatives || []
        assistant.planMeta = {
          rounds_used: event.rounds_used,
          early_stopped: event.early_stopped
        }
      } else if (event.type === 'status') {
        assistant.status = event.message || '正在思考…'
      } else if (event.type === 'tool_start') {
        const label = event.label || event.name || '工具'
        assistant.status = `正在${label}…`
        assistant.steps.push(`开始：${label}`)
      } else if (event.type === 'tool_end') {
        const label = event.label || event.name || '工具'
        assistant.status = `${label}完成`
        assistant.steps.push(`完成：${label}`)
      } else if (event.type === 'token') {
        assistant.content += event.content || ''
        assistant.status = ''
      } else if (event.type === 'replace_content') {
        assistant.content = event.content || ''
        assistant.status = ''
      } else if (event.type === 'done') {
        assistant.status = ''
      } else if (event.type === 'error') {
        assistant.status = ''
        if (!assistant.content) {
          assistant.content = event.message || '请求失败'
        }
        ElMessage.error(event.message || '请求失败')
      }
      scrollToBottom()
    })
  } catch (error) {
    assistant.status = ''
    if (!assistant.content) {
      assistant.content = error.message || '网络异常'
    }
    ElMessage.error(error.message || '网络异常')
  } finally {
    loading.value = false
    assistant.status = ''
    scrollToBottom()
  }
}

const parseMarkdown = (text) => {
  if (!text) return ''
  marked.setOptions({ breaks: true })
  const rawHtml = marked.parse(text)
  // 高亮标准条款引用标签 [文档名 §x.y]
  const highlighted = rawHtml.replace(
    /\[([^\[\]<>]+?§\d+(?:\.\d+)*)\]/g,
    '<span style="display:inline-block;padding:0 5px;margin:0 2px;border-radius:4px;background:#ecf5ff;color:#409eff;font-size:12px;border:1px solid #d9ecff;">[$1]</span>'
  )
  return DOMPurify.sanitize(highlighted)
}
</script>
