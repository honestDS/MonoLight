# MonoLight

[English](./README.md) | **中文**

[![Ask DeepWiki](https://img.shields.io/badge/-Ask_DeepWiki-007ec6?logo=data%3Aimage%2Fpng%3Bbase64%2CiVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAACXBIWXMAAAPoAAAD6AG1e1JrAAACIUlEQVRYw%2B2XP2gUQRTGv7d3JhYWQawkIBaCVWzETos0gmAnVoKNTSoLK0E7EQQrC20sBVFBtLPQRgTBtBaKjYgIQUSxiJq7fT%2BLvCGPJZdNLt4dQj5Y3u7sznzfzLw%2Fs9IO%2FicANiniCujEfWdsQgBLxAbsbraPZcmBfcAt4DNwKQsZNfEUsAB8YRV12LfA6ZHuedg7AO7ed%2Fc%2BUBcbQhbiu%2B6wXIM6EnZWkszMJe2Ke0n6I2la0v51hFeSMLN6OwIK6jJwEBdUYb2MAxRSz6sY4geiahFgLe1Hwq6YWe3us8AN4FQQU4QM64SPY69Xyr43fADgNjAPXHb3peSsD4FDQ0VLEjAHvIhBPS6AHvA1bBO9JPAXcHFbIRtJ5yzwIQZ9CZwAusDJENIkLqsG8DpNyIZJwSUk9wLHgakcesC1JCCjiHm1kYDNOEjptCxpSVK%2F8f73OFLxPLAYM3oCzEX7MXf%2FlJbc%2F8kWpA4HgQdpYI9IWAbeh83whi84cHXL%2B58EPBoQhnmm94EzwE3gZ2p%2FDhzdbhg%2BTaRr01x7ftb4%2FjBwFzjXrCvDpmLW9crVLNeR9CaapoGemb2TdCERW1tNaBNQ8jktwmozqwtpqRNtdWAjARYk39IS12ZWRX7vmJmA71nQZgi36gN7gCvAj5xc3P0jcH7kx7Ik5IC73wsh14GZsZySow5002l4Jr0b6%2Bm4eSyvpAn8lEzsx2QHo8RfUrlN%2BuPq4ksAAAAASUVORK5CYII%3D&labelColor=000000)](https://deepwiki.com/honestDS/MonoLight)

**一个能执行命令、编辑文件和自动运行任务的自托管 AI 助手。**

<p align="center">
  <img src="./docs/banner.webp" alt="MonoLight Banner" width="100%" />
</p>

助手能执行命令和编辑文件后，一次误判或一条误导指令就可能改动真实数据。

MonoLight **把提出操作的 AI 和评估风险的 AI 分开**。配置审计模型后，它会在执行前检查指定的工具调用。如果某次删文件需要确认，系统就等你决定。选择「拒绝」，这次删除就不会执行。

你可以在网页工作台使用，也可以扫码接入微信。模型连接配置、提示词、会话和文件由自托管服务管理，模型请求发往你配置的渠道。

> [!IMPORTANT]
> **关于 PR 与反馈**：欢迎通过 Issue 反馈问题或提出建议。PR 请提交至 `dev` 分支，维护者审核后合入，并按 `dev → test → main` 流程测试与发布。提交前请阅读[贡献指南](./CONTRIBUTING_ZH.md)。

---

## MonoLight 能帮你做什么

### 1. 工具审计与人工确认
- **执行前检查**：独立配置的审计模型为 Shell 命令、文件操作等指定调用评分。服务端执行本地检查，并拦截被目录写入规则判定为违规的调用。
- **人工确认**：需要确认时，可在网页或微信提交决定。已配置的审计模型不可用或评分超时时，这批工具调用不执行。
- **部署边界**：工具按服务进程的系统账号权限运行，不使用内置沙箱。平台通过角色管理会话、记忆和文件的访问权限。

「全程留痕」仍在规划中。[安全机制与验证](./docs/security.md#中文)说明了威胁模型、提示词注入、确认与拒绝规则，并列出了相关集成测试。

### 2. 不只是聊天，真能把活干完
- **文件读写与交付**：会读、改、搜本地文件，能生成图片，做完还能直接把文件或图片发给你。
- **不仅能跑命令，还能盯交互终端**：支持一次性命令和不断线的交互式终端（兼容 Linux 和 Windows），适合运行编译、调试或需要持续输入指令的命令行程序。
- **联网查资料**：内置网页搜索与网页内容抓取，能先查最新信息再帮你干活。
- **拆任务并行做 + 后台/定时跑**：复杂任务会自动列计划清单，还能派多个“子助手”同时分工处理再汇总；耗时长的任务可以丢到后台慢慢跑，也支持设好周期定时自动执行，做完主动给你发结果。
- **共享技能包**：管理员可以预先放入常用流程和脚本，AI 遇到对应任务时会自动查找技能说明并按规范执行。

### 3. 越用越懂你，网页微信都能用
- **跨会话长期记忆**：自动记住你的偏好、习惯和项目背景，下次对话不用重复解释；后台会定期整理合并记忆，避免越记越乱。
- **专属文档知识库**：上传资料就能做检索问答，结合向量检索与结果重排，让 AI 依据你的内部文档干活。
- **网页工作台 + 微信扫码接入**：自带完整的 Vue 管理后台（聊天、审批确认、模型配置、知识库、记忆管理、定时任务、实时与历史日志）及 `/docs` API 文档；同时支持微信扫码接入（基于 OpenClaw），直接在微信里发文字、图片、文件派活，确认危险操作并接收结果推送。
- **多模型自由搭配**：兼容 OpenAI、DeepSeek 等接口格式（支持拉取 OpenRouter 模型列表）。你可以给“主对话、总结、记忆整理、安全审计、生图”分别配最合适的模型，并按优先级和权重路由，不必绑死单一模型。

---

## 3 步快速跑起来

默认打包已包含编译好的网页前端，**不需要安装 Node.js 或 npm**。

### 准备环境
- **系统配置**：最低 2 核 CPU / 2 GB 内存（推荐 2 核 CPU / 8 GB 内存）
- **Python**：3.13 及以上
- **模型要求**：因为要多轮调用工具、整理记忆和安全审计，需使用支持原生工具调用（Tool Calling）且上下文窗口 **32K 以上**（推荐 64K 以上）的模型，不建议用极小上下文的模型。

#### 推荐系统

| 系统范围 | 架构 | 系统库 |
| --- | --- | --- |
| Windows 10 22H2 / Windows 11 24H2 及以上 | x64 | — |
| Ubuntu 22.04/24.04、Debian 12/13、Rocky Linux/AlmaLinux 9/10 | x86_64 / ARM64 | glibc >= 2.28 |
| Alpine 3.22 及以上 | x86_64 / ARM64 | musl >= 1.2 |

#### Linux 系统检查

文件搜索依赖的预编译包在 **x86_64 / ARM64** 上要求 **glibc 2.28 及以上**，或 **musl 1.2 及以上**（如 Alpine）。Ubuntu 20.04/22.04/24.04、Debian 10+、Rocky Linux / AlmaLinux 8+、Alpine 3.13+ 满足这项系统库要求。

在运行 MonoLight 的环境中执行以下命令；容器部署请在容器内执行：

```bash
python --version
cat /etc/os-release
uname -m
ldd --version
```

依次核对 Python、发行版、处理器架构和系统库版本；glibc 与 musl 按实际使用的一种检查即可。

### 启动步骤

1. **安装后端依赖**（项目根目录执行）：

```bash
python -m pip install -r requirements.txt
```

2. **创建并配置 `.env` 文件**（数据库 SQLite 与 MySQL 二选一）：

```dotenv
# 默认使用 SQLite（单文件数据库，开箱即用）
DATABASE_URL=sqlite+aiosqlite:///./data/monolight.db

# 如需改用 MySQL，注释上面一行并启用下面这行
# DATABASE_URL=mysql+aiomysql://username:password@127.0.0.1:3306/monolight

APP_HOST=0.0.0.0
APP_PORT=8001
APP_WORKERS=1

# 本机通知中心监听地址（支持 IPv4/IPv6，包括 0.0.0.0 和 ::）
NOTIFICATION_HOST=127.0.0.1
NOTIFICATION_PORT=8766
# 留空时由 start.py 启动本机中心；远程节点填写共享中心 IP
NOTIFICATION_SERVER_HOST=
# 可选：64 个十六进制字符；留空时从现有系统密钥派生
NOTIFICATION_TOKEN=
```

3. **一键启动**：

```bash
python start.py
```

启动完成后，控制台会打印 `Dashboard access URL: ...`。在浏览器打开该地址，跟着**初始化向导**创建管理员账号并填写模型接口，就可以直接使用了。

> [!TIP]
> `APP_HOST` 必须填写 IP 地址（不支持域名或 `::`）。填 `0.0.0.0` 时表示允许局域网或外网通过服务器实际 IP 访问；如果前面套了 Nginx 等反向代理，建议改为 `127.0.0.1`。

---

## 进阶说明（按需展开）

<details>
<summary>各角色模型的详细上下文与输出指标</summary>

主聊天、上下文总结、记忆整理、安全审计可在后台分别指定不同的对话模型；图像、音频、视频理解与生图仅在使用对应功能时需要模型支持。

| 角色 | 最低要求 | 推荐配置 |
| --- | --- | --- |
| 主聊天模型 | 上下文 32K / 最大输出 16K，支持原生 Tool Calling | 上下文 64K+（复杂任务 128K+）/ 最大输出 20K+，支持多轮并行调用 |
| 上下文总结模型 | 上下文 32K / 最大输出 8K | 上下文 64K+ / 最大输出 16K+ |
| 记忆整理模型 | 上下文 32K / 最大输出 16K | 上下文 64K+ / 最大输出 20K+（45 条触发需 ≥11,520 Tokens，50 条满容量需 12,800 Tokens） |
| 安全审计模型 | 上下文 32K / 最大输出 4K | 上下文 64K+ / 最大输出 8K+，指令遵循能力强 |

> 系统会通过自动总结旧历史、截断当轮过长工具结果以及请求前预算检查来控制上下文大小；已保存的历史工具结果不会在后续请求中被滑动窗口改写。若压缩旧历史后仍放不下当前交互，说明所选模型的上下文窗口不够大。

</details>

<details>
<summary>架构简述：MonoLight 是怎么跑起来的？</summary>

运行 `python start.py` 后，启动器会自动检查前端资源并初始化系统密钥与数据库。`NOTIFICATION_SERVER_HOST` 留空时，启动器按 `NOTIFICATION_HOST` 和 `NOTIFICATION_PORT` 启动本机通知中心并确认就绪；填写共享中心 IP 时，则连接并验证该中心，不启动本机中心。随后启动 **1 个 Web 服务 + 3 个业务 Worker**：
- **通知中心**：提供支持跨机器连接的 TCP 发布/订阅，仅传递唤醒提示和资源引用；任务保存与领取仍由数据库负责。
- **Web 服务**：同时托管网页工作台、HTTP/WebSocket 接口与对话接入入口。
- **`general` Worker**：负责消息平台收发、定时/后台任务执行和会话回复协调（三个角色通过数据库租约各自抢占）。
- **`memory` Worker**：专门负责长期记忆与知识库的异步整理、向量化和发布。
- **`terminal` Worker**：专门托管持久化的交互式终端会话，与主服务做故障隔离。

多机部署时，可在主节点将 `NOTIFICATION_HOST` 设为 `0.0.0.0`（或适用的 IPv6 监听地址），并让 `NOTIFICATION_SERVER_HOST` 留空以启动中心；其他节点将 `NOTIFICATION_SERVER_HOST` 填为主节点 IP。所有节点使用相同的 `NOTIFICATION_PORT`。`NOTIFICATION_HOST` 与 `NOTIFICATION_SERVER_HOST` 仅接受 IP 地址，不支持域名、URL 或 `host:port`；`NOTIFICATION_HOST` 是本机中心的监听地址，只有启动本机中心时使用。通知仍通过原 TCP 协议传输，内置不提供 TLS；跨机器部署应限于可信内网，或使用 VPN/加密隧道，并通过防火墙限制可连接来源。


通知协议使用 UTF-8 编码的单行 JSON，`version` 是公共字段，`type` 标识帧类型；`request_id` 用于请求/响应帧，`EventFrame` 本身不含 `request_id`。发布帧 `type` 为 `publish`，`notification` 字段包含 `notification_id`、`topic`、`event`、`source`、`occurred_at`、`available_at`、`scope`、`resource`、`correlation_id` 和 `data`；其中 `topic`、`event`、`source` 必填，其他有默认值的字段可省略：

```json
{"version":1,"type":"publish","request_id":"req-1","notification":{"notification_id":"n-1","topic":"task.background","event":"task.created","source":"web","resource":{"type":"task","id":"123"}}}
```

`resource.id` 统一使用字符串，以兼容整型任务 ID 和终端 ID。通知主题覆盖 `session.reply`、`task.background`、`task.scheduled`、`message_platform.outbox`、`memory.job`、`knowledge.job`、`terminal.session`、`terminal.command` 等，也允许自定义。中心按 `topic` 广播；`scope` 可用 `uid`、`session_id`、`profile_id`、`worker_id` 等字段提示业务定位，不作为授权依据；`source` 以认证连接的 `client_id` 为准。发布确认回执表示中心已接收；`recipient_count` 表示成功排入当前匹配订阅连接的数量。若为 `0`，中心不会保存通知等待后来订阅；发布确认也不代表业务已完成。订阅首次连接或重连时都会收到 `ReadyFrame`，接入通知的消费者据此补查数据库。任务提交成功后才发布通知；`available_at` 仅作提示，定时处理仍由消费者负责。

通知认证 token 可通过 `NOTIFICATION_TOKEN` 覆盖：配置值会先去除首尾空白并转为小写，必须是 64 个十六进制字符，且所有连接同一中心的节点必须配置相同值。留空时仍从现有系统密钥经 HMAC 派生；只有各节点系统密钥一致时，跨机派生的 token 才会一致。跨机器部署建议使用专用随机通知凭证，并通过安全配置渠道分发；不要将实际系统密钥或通知凭证写入 README 或提交到版本库。

任一后台进程异常退出时，启动器会自动清理其余进程；多台机器连接同一个数据库时，各 Worker 会自动竞争租约并在节点下线后自动接管。

</details>

<details>
<summary>前后端分离部署 / 本地开发调试 / 运行测试</summary>

#### 1. 前后端分离部署（需要 Node.js 与 npm）
- 后端仍需通过 `python start.py` 启动，且**不要删除** `app/static/dashboard/` 里的预构建资源。
- 推荐用独立静态服务器托管前端，并将 `/api`（含 WebSocket Upgrade）反向代理到后端，保持浏览器同源；此时根 `.env` 保持下列变量注释即可。
- 仅当需要浏览器跨域直连后端时，才在根 `.env` 取消注释并配置构建期变量（注意：初始化登录使用 `SameSite=Strict` Cookie，跨域直连要求前后端为同一主域下的 HTTPS 子域；`VUE_APP_API_BASE_URL` 需带 `/api/v1`，`VUE_APP_WS_BASE_URL` 只填根地址）：

```dotenv
# VUE_APP_API_BASE_URL=https://api.example.com/api/v1
# VUE_APP_WS_BASE_URL=wss://api.example.com
```

在 `dashboard` 目录安装依赖并构建（产物固定输出到 `app/static/dashboard/`）：

```bash
cd dashboard
npm ci
npm run build
```

#### 2. 本地开发模式
终端 1 在根目录运行 `python start.py`，终端 2 进入 `dashboard` 启动热更新服务（会自动读取根 `.env` 的 `APP_HOST` 和 `APP_PORT` 代理 `/api`；改了地址端口后重启即可）：

```bash
cd dashboard
npm ci
npm run serve
```

如需单独调试各进程，先执行一次初始化，再分别启动：

`NOTIFICATION_SERVER_HOST` 留空的本机中心节点可运行通知中心进程；已配置共享中心的远程节点只需连接该中心，应跳过 `python -m app.workers.notification`。

```bash
python -c "import asyncio; from start import initialize_system; asyncio.run(initialize_system())"
python -m app.workers.notification
python main.py
python -m app.workers.general
python -m app.workers.memory
python -m app.workers.terminal
```

（`message_platform`、`background_task`、`session_reply` 保留有独立调试入口，日常部署请统一用 `general`。）

#### 3. 运行自动化测试

```bash
PYTHONPATH=. pytest tests/
```

</details>

<details>
<summary>常见问题：Windows 上创建长期记忆时整个服务无报错退出怎么办？</summary>

**现象**：开启长期记忆后，创建记忆时服务突然退出且日志里没有 Python 报错，WebUI 里留下状态为“处理中”的空记录；重启后自动恢复该任务又会再次退出。

**原因**：通常是 Windows 系统的 Microsoft Visual C++ 运行库版本过旧（如 `14.36.32532.0`），与 Chroma 等原生依赖发生访问冲突（可在 Windows“事件查看器 → Windows 日志 → 应用程序”中看到 `python.exe` 报错，故障模块 `MSVCP140.dll`，异常代码 `0xc0000005`）。

**处理方法**：
1. 停止 MonoLight 所有进程，备份数据库和向量数据目录。
2. 安装或修复[微软官方最新 x64 Visual C++ v14 运行库](https://aka.ms/vc14/vc_redist.x64.exe)（无需安装 Visual Studio，详见[微软说明](https://learn.microsoft.com/zh-cn/cpp/windows/latest-supported-vc-redist)）。
3. 重启 Windows 后重新启动 MonoLight。

> 请勿通过重装 pip 依赖、删库或从第三方下载单个 `MSVCP140.dll` 覆盖系统文件来解决。

</details>

---

## 界面预览

清晰的对话页面与任务执行过程展示：

<p align="center">
  <img src="./docs/screenshot.png" alt="MonoLight 对话界面" width="100%" />
</p>

完整的后台管理与配置页面（模型渠道、知识库、提示词、定时任务、消息平台等）：

<p align="center">
  <img src="./docs/screenshot2.png" alt="MonoLight 配置界面 1" width="100%" />
</p>
<p align="center">
  <img src="./docs/screenshot3.png" alt="MonoLight 配置界面 2" width="100%" />
</p>
<p align="center">
  <img src="./docs/screenshot4.png" alt="MonoLight 配置界面 3" width="100%" />
</p>
<p align="center">
  <img src="./docs/screenshot5.png" alt="MonoLight 配置界面 4" width="100%" />
</p>
<p align="center">
  <img src="./docs/screenshot6.png" alt="MonoLight 配置界面 5" width="100%" />
</p>

实时日志，用于查看运行状态和排查问题：

<p align="center">
  <img src="./docs/screenshot7.png" alt="MonoLight 实时日志" width="100%" />
</p>

---

## 当前进度与未来规划

**近期重点**：修复遗留问题，持续优化子代理协作工具。

**接下来的计划**：
- **核心能力**
  - [ ] **全模态支持**：在文本、图片、文件之外，支持音频、视频等多媒体上传与交互。
  - [ ] **对话式系统配置**：支持通过和 AI 对话直接调整与管理系统配置。
  - [ ] **WebUI 数据看板**：提供系统运行状态、会话数据与模型调用统计看板。
  - [ ] **长期记忆标准与导入导出**：定义通用存储标准，支持记忆按标准格式导出与导入。
- **生态扩展**
  - [ ] **企业级审计报告**：基于现有的双模型审计机制，自动生成并发送审计报告，并在发送后立即清除服务端暂存的审计数据，降低篡改与泄露风险。
  - [ ] **QQ 平台接入**：新增 QQ 消息平台适配器。

---

## 文档

- 贡献指南（PR 提交与合并流程）：[CONTRIBUTING_ZH.md](./CONTRIBUTING_ZH.md)
- 架构说明：[ARCHITECTURE.md](./ARCHITECTURE.md)
- 开发指南：[DEVELOPMENT_GUIDE.md](./DEVELOPMENT_GUIDE.md)

---

## 致谢

MonoLight 的诞生离不开开源社区的滋养。以下项目为我们提供了重要的设计灵感与思路参考：

- **[LinuxDo](https://linux.do)** —— 提供了大量前沿 AI 相关的知识与灵感。
- **[New API](https://github.com/QuantumNous/new-api)** —— MonoLight 的**模型渠道路由与多模型调度**设计深受其启发。
- **[AstrBot](https://github.com/AstrBotDevs/AstrBot)** —— MonoLight 的**知识库工具化与 IM 平台接入**思路借鉴了该项目的优秀实践。

感谢开源社区中每一位先行者的探索与分享。

## 开源协议

自提交 `5909b97e4b4e0af055116f861f8e7519e17cd43f` 对应的版本起（含该版本），MonoLight 采用 [MIT 许可证](./LICENSE) 开源。此前的版本沿用各自发布时的许可证。
