import { getModelReasoningEfforts } from '../utils/channelModelMetadata.js'
import { DEFAULT_CHAT_MAX_TOKENS } from './channelModel.js'

// 公共常量
// 分页相关
export const PAGE_SIZE = 20
export const SESSION_MAX_TURNS_UPPER_BOUND = 2147483647

// 路由名称映射
export const routeNameMap = {
  '/': 'common.menu.chat',
  '/users': 'common.menu.users',
  '/memories': 'common.menu.memories',
  '/knowledge-base': 'common.menu.knowledge_base',
  '/profiles': 'common.menu.system',
  '/channels': 'common.menu.system',
  '/message-platforms': 'common.menu.system',
  '/prompts': 'common.menu.system',
  '/scheduled-tasks': 'common.menu.scheduled_tasks',
  '/logs/realtime': 'common.menu.logs',
  '/logs/history': 'common.menu.logs',
  '/docs': 'common.menu.docs',
  '/skills': 'common.menu.skills',
  '/support': 'common.menu.support'
}

export const MEMORY_TYPES = ['fact', 'preference', 'project', 'todo', 'constraint']
export const MEMORY_JOB_STATUSES = ['pending', 'running', 'retry', 'succeeded', 'failed', 'cancelled']
export const MEMORY_JOB_OPERATIONS = ['create', 'update', 'restore', 'reindex', 'delete_cleanup', 'embedding_migration', 'create_with_eviction', 'organize', 'organize_merge']
export const MEMORY_MIGRATION_STATUSES = ['preparing', 'building', 'catching_up', 'validating', 'switching', 'succeeded', 'failed', 'cancelled']

export const SHELL_TOOL_NAME = 'execute_shell'
export const FILE_TOOL_NAME = 'file_tool'
export const WEB_TOOL_NAME = 'web_tool'
export const SEND_FILE_TO_USER_TOOL_NAME = 'send_file_to_user'
export const MANAGE_BACKGROUND_TASKS_TOOL_NAME = 'manage_background_tasks'
export const MANAGE_SCHEDULED_TASKS_TOOL_NAME = 'manage_scheduled_tasks'
export const IMAGE_GENERATION_TOOL_NAME = 'generate_image'
export const READ_MULTIMODAL_FILE_TOOL_NAME = 'read_multimodal_file'
export const MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_NAME = 'manage_memory_and_knowledge'

// 默认渠道配置
const defaultChannelConfig = () => ({
  chat_timeout: 60.0,
  rerank_timeout: 15.0,
  rules: []
})

export const defaultSessionSettings = () => ({
  goal_mode: true,
  max_turns: 5,
  stream_llm_request: true,
  enable_markdown: true,
  show_tool_calls: true,
  show_reasoning: true
})

// 默认配置结构（用于 ProfilesView.vue）—— 渠道管理架构
export const defaultProfileConfigs = (defaults = {}) => ({
  channel: {
    chat_channel: defaultChannelConfig(),
    subagent_channel: defaultChannelConfig(),
    context_summary_channel: defaultChannelConfig(),
    auxiliary_channel: defaultChannelConfig(),
    rerank_channel: defaultChannelConfig(),
    image_generation_channel: defaultChannelConfig(),
  },
  session: defaultSessionSettings(),
  security: { audit_channel_id: null, audit_model_id: null, audit_threshold: 5, audit_confirmation_timeout_seconds: 600, audit_report_language: 'zh', audit_depth: 3, protect_system_directories: true },
  tool: {
    tool_timeout: 30,
    image_generation_timeout: 60,
    image_compression_enabled: true,
    image_compression_threshold_kb: defaults.tool?.image_compression_threshold_kb,
    max_parallel_tools: 5,
    executor_max_workers: 10,
    background_task_max_concurrency: 2,
    scheduled_task_max_concurrency: 4,
    subagent_max_concurrency: 4,
    firecrawl_api_key: '',
    enabled_tools: [SHELL_TOOL_NAME, FILE_TOOL_NAME, WEB_TOOL_NAME, SEND_FILE_TO_USER_TOOL_NAME, MANAGE_BACKGROUND_TASKS_TOOL_NAME, MANAGE_SCHEDULED_TASKS_TOOL_NAME, IMAGE_GENERATION_TOOL_NAME, READ_MULTIMODAL_FILE_TOOL_NAME],
    allowed_operation_dirs: [],
    file_send_max_count: 10,
    file_send_max_single_size_mb: 50,
    file_send_max_total_size_mb: 100,
    file_send_blocked_extensions: []
  },
  other: {
    context_summary_threshold_percent: 90,
    context_summary_max_concurrency: 4
  },
  memory: {
    enabled: false,
    precheck_enabled: true,
    embedding_channel_id: null,
    embedding_model_id: null,
    top_k: 5,
    candidate_k: 10,
    chat_history: {
      top_k: 5,
      candidate_k: 500
    },
    knowledge: {
      top_k: 5,
      candidate_k: 20
    }
  }
})

// 默认渠道规则
export const defaultChannelRule = () => ({
  channel_id: null,
  model_id: '',
  reasoning_effort: null,
  priority: 1,
  weight: 1,
})

// 默认模型条目（渠道下）
export const defaultModelEntry = () => ({
  model_id: '',
  usage: 'CHAT',
  protocol: 'OPENAI',
  image_understanding: false,
  audio_understanding: false,
  video_understanding: false,
  context_window_k: 64,
  temperature: 0.7,
  top_p: 1,
  reasoning_efforts: [],
  max_tokens: DEFAULT_CHAT_MAX_TOKENS,
  embedding_dimensions: null,
  embedding_timeout: 30,
  rerank_timeout: 15,
  is_enabled: true,
  size: '1024x1024',
  quality: 'auto',
  advanced_settings: {},
  description: '',
})

export const normalizeModelEntry = (entry) => {
  const defaults = defaultModelEntry()

  if (!entry || typeof entry !== 'object' || Array.isArray(entry)) {
    return defaults
  }

  return {
    ...defaults,
    ...entry,
    max_tokens: entry.max_tokens ?? DEFAULT_CHAT_MAX_TOKENS,
    reasoning_efforts: getModelReasoningEfforts(entry),
    advanced_settings: entry.advanced_settings && typeof entry.advanced_settings === 'object' && !Array.isArray(entry.advanced_settings)
      ? { ...entry.advanced_settings }
      : {}
  }
}

// 默认渠道表单
export const defaultChannelForm = () => ({
  name: '',
  api_key: '',
  base_url: '',
  http_proxy: '',
  is_active: true,
  model_ids: []
})

// 默认用户表单
export const defaultUserForm = () => ({
  uid: null,
  username: '',
  password: '',
  is_active: true
})
