# 喵~_rag 知识库插件

~源于 cat-c-rag 知识库项目，支持 alist 增量备份与跨平台部署。

AstrBot RAG 知识库插件，通过挂载 喵~_rag 服务实现长期记忆、群聊总结、项目管理，突破上下文限制。安装本插件会替代原 AstrBot 知识库 Agent 部分（替代原生 `astr_kb_search`，让 LLM 优先使用本项目工具）。

> 写在开头~ 本项目做到轻量化，插件包不内置 RAG 二进制，安装时自动从 GitHub Release 拉取 cat-c-rag 最新版本，无需手动下载。

## 功能特性

### 自动功能
- **消息自动入库**：所有对话消息自动存储到原始文件库，带用户名和时间标签
- **智能上下文注入**：LLM 请求时自动跨三个知识库检索，注入相关历史信息（可开关）
- **知识库自动创建**：插件启动时自动验证并创建所需的三个知识库
- **自动总结入库**：消息累积达到阈值时自动调用 LLM 总结，入库到长记忆库
- **替代原生知识库**：移除 AstrBot 原生 `astr_kb_search` 工具，并在 system_prompt 注入引导语让 LLM 优先使用本项目工具

### Agent 工具（LLM 自主调用）
插件向 LLM 注册三个 Agent 工具，LLM 可通过自然语言描述自主调用：
- `arecall_to_ragFragment` - 跨所有知识库召回相关片段
- `get_ragRepository` - 获取知识库列表 / 按权限单库检索
- `rag_warehousing` - 入库到指定知识库

### 管理指令
- `/rag_status` - 查看 RAG 服务和知识库状态
- `/rag_search <查询内容>` - 手动检索知识库
- `/rag_summary [时间]` - 生成指定时间段消息总结并入库到长记忆库（管理员）
- `/rag_summary_now` - 立即总结当前会话累积消息入库到长记忆库（管理员）
- `/rag_project <项目名> <内容>` - 项目信息结构化入库（管理员）
- `/rag_update` - 检查并更新 RAG 二进制到 GitHub 最新版本（管理员）
- `/rag_clear` - 清空原始文件库（管理员）
- `/rag_skill` - 查看已加载的插件 Skill
- `/rag_reload_skill` - 重新加载插件 Skill（管理员，无需重启）
- `/rag_help` - 显示帮助信息

### 插件 Skill（指导 LLM 主动调用 RAG 工具）
插件内置 `skill.md`（YAML 头 + Markdown 正文），加载后会自动注入到 LLM 请求的 system_prompt 中，指导 LLM 在以下场景主动使用 RAG 工具：
- **聊天场景**：用户问题/群聊内容不清晰、涉及人名/事件/时间时，构造多角度查询从历史消息/长期记忆中召回
- **项目场景**：跟新项目时与库中已有内容对齐；新项目时先查找是否已存在；不确认时询问用户项目名
- **主动入库**：项目更新时按 `[项目名][目的][版本][改动版本]描述` 格式入库到项目库（单条 ≤ 1000 字）

可通过配置 `enable_skill_injection`（默认 true）关闭注入；编辑 `skill.md` 后用 `/rag_reload_skill` 热重载。

### 三个知识库
1. **原始文件库** (`raw_messages`)：存储原始对话消息
2. **长记忆保存库** (`long_memory`)：存储模型总结后的长期记忆
3. **项目库** (`projects`)：存储项目模块信息

## 安装

### 前置要求
- AstrBot >= 4.16
- 网络：首次启动需要可访问 GitHub（用于自动下载 RAG 二进制）

### 安装步骤
1. 将插件目录复制到 AstrBot 的 `data/plugins/` 下
2. 在 AstrBot WebUI 中启用插件
3. 插件首次启动时会自动从 [cat-c-rag Releases](https://github.com/ShaoNianGao/cat-c-_rag/releases) 下载对应系统的 RAG 二进制
4. RAG 服务启动后自动创建三个知识库，开箱即用

> Windows 用户若遇到 SSL 证书验证失败，插件已内置容错处理，无需额外配置。
> Linux 用户若遇 ICU 缺失（进程退出 code=-6），插件已自动启用 .NET 全球化不变模式。

## 配置

在 AstrBot WebUI 的插件配置页面可调整：

### 基础配置
| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `rag_ws_host` | 127.0.0.1 | RAG 服务主机地址 |
| `rag_ws_port` | 8888 | RAG 服务端口 |
| `raw_kb_id` | raw_messages | 原始文件库 ID |
| `memory_kb_id` | long_memory | 长记忆库 ID |
| `project_kb_id` | projects | 项目库 ID |

### 检索配置
| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `recall_top_k` | 5 | 召回条数 |
| `recall_threshold` | 0.5 | 相似度阈值 |
| `enable_rerank` | true | 启用重排序 |
| `enable_keyword_search` | true | 启用关键词检索增强 |
| `auto_ingest` | true | 自动入库消息 |
| `enable_direct_input_rag` | true | 启用直接输入 RAG 检索 |

### RAG 二进制下载与更新
| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `rag_repo_url` | `https://github.com/ShaoNianGao/cat-c-_rag/releases/` | RAG 仓库 Release 地址 |
| `rag_auto_update` | false | 启动时自动检查更新 |
| `rag_mirror_urls` | （空，使用内置镜像） | 下载加速镜像列表 |
| `rag_asset_name_win` | win | Windows 包匹配关键字 |
| `rag_asset_name_linux` | linux | Linux 包匹配关键字 |

### Agent 工具配置
| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `replace_native_kb` | true | 替代原生知识库工具 |
| `kb_agentic_mode` | true | Agent 工具模式（注册工具给 LLM 自主调用） |
| `auto_inject_context` | true | 自动注入 RAG 上下文 |
| `tool_priority_prompt` | （默认引导语） | 注入 system_prompt 的引导语 |

### Skill 配置
| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `enable_skill_injection` | true | 是否将 `skill.md` 内容注入到 LLM 的 system_prompt |
| `skill_file` | skill.md | Skill 文件路径（相对插件目录） |

## WebUI 管理

在 AstrBot WebUI 中可配置：
- **重排序模型**：对召回结果二次排序，提升相关性
- **嵌入模型**：用于向量化文本

## 工作原理

### 用户输入检索流程
```
用户消息 → AstrBot 事件
  ├─ @filter.on_message() 监听所有消息
  │   └─ 异步入库 → WS: ingest(text, kb_id="raw_messages", tags=["原始", user])
  │
  ├─ @filter.on_llm_request() 拦截 LLM 请求
  │   ├─ 步骤1：移除原生 astr_kb_search 工具，注入引导语
  │   ├─ 步骤2：Agent 工具模式 - 注册 arecall_to_ragFragment 等工具
  │   └─ 步骤3：自动注入上下文 - 跨三库检索 → WS: recall(query, kb_ids, top_k)
  │       └─ 将结果通过 TextPart.mark_as_temp() 注入到 extra_user_content_parts
  │
  └─ @filter.command() 管理指令
      └─ /rag_status, /rag_search, /rag_summary, /rag_summary_now, /rag_project, /rag_update
```

### 直接输入、用户注入、群聊总结流程
```
消息累积 → 攒批阈值（条数/字数/超时）
  ├─ 入原始文件库
  └─ 累积到 pending_summary → 达 summary_count_threshold(50)
      └─ 调 LLM 总结 → 入 long_memory 库

手动触发：
  ├─ /rag_summary [时间]    - 检索指定时间段原始库消息 → LLM 总结 → 入长记忆库
  └─ /rag_summary_now       - 直接取当前会话 pending_summary → LLM 总结 → 入长记忆库
```

## 依赖

- `aiohttp` - 异步 HTTP/WebSocket 客户端
- `websockets` - WebSocket 支持

## 依赖的 RAG 服务

- 项目：[cat-c-rag](https://github.com/ShaoNianGao/cat-c-_rag)
- 通信：WebSocket（默认 `ws://127.0.0.1:8888`）
- 运行时：.NET 自包含二进制（Windows / Linux）

## 许可证

AGPL-3.0
