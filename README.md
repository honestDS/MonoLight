# MonoLight

**English** | [中文](./README_ZH.md)

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/honestDS/MonoLight)

**A self-hosted AI assistant for running commands, editing files, and automating tasks.**

<p align="center">
  <img src="./docs/banner.webp" alt="MonoLight Banner" width="100%" />
</p>

When an assistant can run commands or edit files, a mistake or a misleading instruction can change real data.

MonoLight separates **the AI that proposes actions from the AI that reviews their risks**. When you configure an audit model, it reviews designated tool calls before execution. If a file deletion needs confirmation, MonoLight waits for your decision. Choosing **Reject** closes the request without running the deletion.

Use MonoLight in the web dashboard, or scan a QR code to connect it to WeChat and assign tasks from anywhere. The self-hosted service manages model settings, prompts, conversations, and files, and sends model requests to the providers you configure.

> [!IMPORTANT]
> **Pull requests and feedback**: The project is still in early development and its architecture changes frequently. **We're not accepting pull requests yet.** Please open an issue to report a problem or suggest an improvement. Every piece of feedback matters.

---

## What MonoLight Can Do for You

### 1. Tool review and user approval
- **Pre-execution checks**: A separately configured audit model scores shell commands, file operations, and other designated calls. The server applies its own checks and blocks calls denied by the write policy.
- **Human approval**: Calls flagged for confirmation wait for your decision in the web dashboard or WeChat. If the configured audit model is unavailable or times out during scoring, the affected tool round does not run.
- **Deployment boundary**: Tools run with the service account's permissions, without a built-in sandbox. Roles govern access to platform-managed sessions, memories, and files.

End-to-end audit trails are planned. See [Safety mechanisms and verification](./docs/security.md#english) for the threat model, prompt injection, approval and rejection rules, and integration tests.

### 2. More than chat: get work done
- **File editing and delivery**: It can read, edit, and search local files, generate images, and send the resulting files or images directly to you.
- **Commands and interactive terminals**: Supports one-off commands and persistent interactive terminals on Linux and Windows, suitable for builds, debugging, or command-line programs that require continued input.
- **Web research**: Built-in web search and web page fetching let it check the latest information before doing the work.
- **Parallel, background, and scheduled work**: MonoLight makes a checklist for complex tasks, can delegate work to multiple subagents in parallel, and combines their results. Run long jobs in the background or set a recurring schedule. MonoLight sends you the results when the work is done.
- **Shared skill packages**: Administrators can add common workflows and scripts. For matching tasks, AI finds the relevant skill instructions and follows them.

### 3. Learns what matters to you, on the web and in WeChat
- **Cross-session long-term memory**: It remembers your preferences, habits, and project context so you do not need to repeat them. Background memory organization regularly consolidates memories and keeps them manageable.
- **Private document knowledge base**: Upload documents for retrieval and Q&A. Vector retrieval and reranking help AI work from your internal documents.
- **Web dashboard and WeChat access**: The Vue dashboard includes chat, approvals, model configuration, knowledge bases, memory management, scheduled tasks, and live and historical logs. API docs are available at `/docs`. Scan a QR code to connect WeChat via OpenClaw, then send text, images, or files to assign tasks, approve high-risk actions, and receive results.
- **Flexible multi-model setup**: Compatible with OpenAI and DeepSeek API formats, and can fetch model lists from OpenRouter. Assign separate models for main chat, summarization, memory organization, safety auditing, and image generation, then route by priority and weight instead of relying on one model.

---

## Quick Start in 3 Steps

The prebuilt frontend is included by default, so **Node.js and npm are not required**.

### Prepare the Environment

- **System configuration**: 2 CPU cores / 2 GB RAM minimum (2 CPU cores / 8 GB RAM recommended)
- **Python**: 3.13 or later
- **Model requirements**: Because MonoLight performs multi-turn tool calls, memory organization, and safety audits, the **main model** must support native Tool Calling and have a context window of **32K tokens or more** (**64K or more recommended**). Models with very small context windows are not recommended.

#### Recommended systems

| System versions | Architecture | System library |
| --- | --- | --- |
| Windows 10 22H2 / Windows 11 24H2 or later | x64 | — |
| Ubuntu 22.04/24.04, Debian 12/13, Rocky Linux/AlmaLinux 9/10 | x86_64/ARM64 | glibc >= 2.28 |
| Alpine 3.22 or later | x86_64/ARM64 | musl >= 1.2 |

#### Linux System Check

For **x86_64 / ARM64**, the prebuilt file-search dependency requires **glibc 2.28 or later**, or **musl 1.2 or later** (for example, Alpine). Ubuntu 20.04/22.04/24.04, Debian 10+, Rocky Linux / AlmaLinux 8+, and Alpine 3.13+ meet this system-library requirement.

Run these commands in the environment where MonoLight will run; for containers, run them inside the container:

```bash
python --version
cat /etc/os-release
uname -m
ldd --version
```

These show the Python version, distribution, CPU architecture, and system-library version. Check whichever of glibc or musl your environment uses.

### Startup Steps

1. **Install backend dependencies** (run from the project root):

   ```bash
   python -m pip install -r requirements.txt
   ```

2. **Create and configure the root `.env` file** (choose either SQLite or MySQL):

   ```dotenv
   # Use SQLite by default (single-file database, ready to use)
   DATABASE_URL=sqlite+aiosqlite:///./data/monolight.db

   # To use MySQL instead, comment out the line above and enable the line below
   # DATABASE_URL=mysql+aiomysql://username:password@127.0.0.1:3306/monolight

   APP_HOST=0.0.0.0
   APP_PORT=8001
   APP_WORKERS=1

   # Notification center listener used when this node runs the center
   NOTIFICATION_HOST=127.0.0.1
   NOTIFICATION_PORT=8766

   # Blank starts a local center; set an IP literal to connect to a shared center
   NOTIFICATION_SERVER_HOST=

   # Optional shared 64-character hexadecimal token; blank derives it from the system key
   NOTIFICATION_TOKEN=
   ```

3. **Start with one command**:

   ```bash
   python start.py
   ```

After startup completes, the console prints `Dashboard access URL: ...`. Open that address in a browser and follow the **initialization wizard** to create an administrator account and enter the model API settings.

> [!TIP]
> `APP_HOST` must be an IP address (hostnames and `::` are not supported). `0.0.0.0` listens on all network interfaces; other devices should use the server's actual IP address. The printed loopback URL (`127.0.0.1`) is local to the server. When using a reverse proxy, `127.0.0.1` is recommended.

---

## Advanced Setup and Reference

<details>
<summary>Detailed context and output metrics for each model role</summary>

The backend lets you configure separate chat models for main chat, context summarization, memory organization, and security auditing; image, audio, and video understanding plus image generation only require model support when the corresponding features are used.

The table below uses tokens for context and maximum output lengths.

| Model role | Minimum | Recommended |
| --- | --- | --- |
| Main chat model | 32K context / 16K max output, native tool calling | 64K+ context (128K+ for complex tasks) / 20K+ max output, multi-turn and parallel calls |
| Context summarization model | 32K context / 8K max output | 64K+ context / 16K+ max output |
| Memory organization model | 32K context / 16K max output | 64K+ context / 20K+ max output (45-item trigger requires >= 11,520 tokens; 50-item full capacity requires 12,800 tokens) |
| Security audit model | 32K context / 4K max output | 64K+ context / 8K+ max output, strong instruction following |

> The system controls context size by automatically summarizing old history, truncating only overly long tool results from the current turn, and checking the budget before each request; saved historical tool results are not rewritten by the sliding window. If the current interaction still does not fit after old history is compacted, the selected model's context window is too small.

</details>

<details>
<summary>How MonoLight runs</summary>

Running `python start.py` checks for the prebuilt frontend assets and initializes the system keys and database. When `NOTIFICATION_SERVER_HOST` is blank, the launcher starts a local notification center using `NOTIFICATION_HOST` as its listener address. When it is set, the launcher connects to and authenticates with that shared center without spawning or stopping it. After the center is ready, the launcher starts the existing **one Web service plus three background Worker processes**:
- **Notification center (center-hosting node only)**: Provides TCP publish/subscribe for wake-up hints and resource references; tasks remain stored and claimed through the database.
- **Web service**: Hosts the dashboard, HTTP/WebSocket endpoints, and conversation integrations.
- **`general` Worker**: Handles messaging and scheduled tasks, general background jobs, and session replies. Each of these three roles uses a separate database lease.
- **`memory` Worker**: Runs background jobs that organize and publish long-term memories and knowledge-base entries, including generating their embeddings.
- **`terminal` Worker**: Hosts persistent interactive terminal sessions in a separate process for fault isolation.

In `general`, session replies, background and scheduled tasks, message-platform configuration, and outbox delivery are woken by post-commit notifications, the next due time, and periodic rechecks. The database remains responsible for saving jobs, claiming them, renewing leases, and recovering from failures.

Within the `memory` process, the long-term-memory and knowledge-job consumers share the notification integration, subscribe to their respective topics, and use the same wake-up pattern. They recheck the database on initial connection and reconnect; knowledge-organization parent jobs continue processing as their child jobs change. The Web service and `terminal` Worker share the notification publisher, while the terminal's own task-consumption flow remains unchanged.

#### Shared notification center across machines

For a single-machine deployment, leave `NOTIFICATION_SERVER_HOST` blank. To share one center across machines, designate a primary node: leave this variable blank on that node and set `NOTIFICATION_HOST` to the center's listener IP. IPv4 and IPv6 literals are supported, including the wildcard addresses `0.0.0.0` and `::`. On each remote node, set `NOTIFICATION_SERVER_HOST` to the primary node's reachable IP literal and use the same `NOTIFICATION_PORT`. The remote launcher connects to the existing center and starts only its Web service and three Workers; it does not start or stop a center. Continue using a shared database for all instances.

`NOTIFICATION_HOST` and `NOTIFICATION_SERVER_HOST` accept IP literals only, not DNS names, URLs, or addresses with an embedded port. Use the primary node's reachable address for remote connections, not a wildcard listener address. `NOTIFICATION_TOKEN` is optional and must be the same 64-character hexadecimal token on every participant; surrounding whitespace is trimmed and hexadecimal case is normalized. When blank, authentication uses the existing HMAC derivation from the system channel encryption key, so every machine must have the same system key. A dedicated random shared notification token is recommended for multi-machine deployments. The TCP protocol has no built-in TLS: use a trusted private network, VPN, or encrypted tunnel, and restrict access to the notification port with firewall source rules.

The wire protocol uses one UTF-8 JSON object per line. `version`, `type`, and `request_id` correlate request and response frames; pushed `event` frames do not require a `request_id`. A publish frame uses `type="publish"` and nests its notification body under `notification`:

```json
{"version":1,"type":"publish","request_id":"req-1","notification":{"notification_id":"n-1","topic":"task.background","event":"task.created","source":"web","resource":{"type":"task","id":"123"}}}
```

The notification body supports `notification_id`, `topic`, `event`, `source`, `occurred_at`, `available_at`, `scope`, `resource`, `correlation_id`, and `data`; `topic`, `event`, and `source` are required, while fields with defaults may be omitted. `resource.id` is always a string. `scope` supports `uid`, `session_id`, `profile_id`, and `worker_id` as location hints only, not authorization. Existing topics include `session.reply`, `task.background`, `task.scheduled`, `message_platform.outbox`, `memory.job`, `knowledge.job`, `terminal.session`, and `terminal.command`; new topics require no notification-center routing code changes.

The center broadcasts by `topic`, and binds `source` to the authenticated connection's `client_id`. A `Published` acknowledgment confirms that the center received the notification; `recipient_count` is the number of currently matching subscriber connections to which it was successfully enqueued. A count of `0` means no notification is waiting for future subscribers, and does not mean a Worker has processed it. Every initial subscription and reconnect receives a `ReadyFrame`, which tells consumers to recheck the database. Publish only after the associated task is committed; `available_at` is advisory, and consumers remain responsible for scheduling. By default, the authentication token is derived from the existing system channel encryption key; configure the same optional `NOTIFICATION_TOKEN` on all participants to use a dedicated shared token instead. The center does not persist tasks.

If a Worker exits unexpectedly, the launcher cleans up the remaining processes. For multi-instance deployments, all instances must share the same database. Workers coordinate through leases, so another instance can take over after the previous node goes offline or its lease expires.

</details>

<details>
<summary>Separate deployment, local development, and tests</summary>

#### 1. Separate Frontend and Backend Deployment (requires Node.js and npm)

The backend must still be started with `python start.py`. The current launcher still requires the prebuilt files under `app/static/dashboard/`, even if an external frontend does not use them, so they must not be removed.

Building the frontend requires Node.js and npm. Keeping the browser same-origin is recommended: host the frontend with an independent static server and reverse-proxy `/api` (including WebSocket upgrades) to the backend. In this mode, leave the following root `.env` variables commented out so the frontend uses `/api/v1` on the current browser origin:

```dotenv
# VUE_APP_API_BASE_URL=https://api.example.com/api/v1
# VUE_APP_WS_BASE_URL=wss://api.example.com
```

Only uncomment and configure these variables when the browser must access the backend directly across origins. `VUE_APP_API_BASE_URL` must include `/api/v1`. `VUE_APP_WS_BASE_URL` should contain only the WebSocket service root address or reverse-proxy prefix, not the final `/api/v1/.../ws` endpoint. These are frontend build-time variables, so the frontend must be rebuilt after changing them:

```bash
cd dashboard
npm ci
npm run build
```

Build output is always written to `app/static/dashboard/`. Copy or publish those assets to the independent static server described above afterward.

The initialization flow uses `SameSite=Strict` cookies. For direct cross-origin access, the frontend and backend should at minimum be HTTPS subdomains under the same site, such as `console.example.com` and `api.example.com`. Completely unrelated sites will cause the initialization session to fail. HTTPS and WSS are recommended for production deployments.

#### 2. Local Development

In terminal 1, run `python start.py` from the project root. In terminal 2, enter `dashboard` and start the hot-reload server. It automatically reads `APP_HOST` and `APP_PORT` from the root `.env` and proxies `/api` HTTP and WebSocket requests. Restart the development server after changing the address or port:

```bash
cd dashboard
npm ci
npm run serve
```

For individual process debugging, run initialization once, then start each process separately:

```bash
python -c "import asyncio; from start import initialize_system; asyncio.run(initialize_system())"
# Run only on the node hosting the local notification center; skip on remote nodes.
python -m app.workers.notification
python main.py
python -m app.workers.general
python -m app.workers.memory
python -m app.workers.terminal
```

The independent entry points `message_platform`, `background_task`, and `session_reply` are retained for targeted debugging only. Use `general` for routine deployment.

#### 3. Run Automated Tests

From the project root:

```bash
PYTHONPATH=. pytest tests/
```

</details>

<details>
<summary>FAQ: Why does MonoLight quit without an error when creating long-term memories on Windows?</summary>

**Symptoms**: With long-term memory enabled, MonoLight may shut down while saving a memory, without a Python exception in the logs. The dashboard may show an empty memory marked "Processing." When the job resumes after a restart, it can trigger the same crash.

**Likely cause**: In **Windows Event Viewer → Windows Logs → Application**, look for an error involving `python.exe`. If it lists `MSVCP140.dll` and exception code `0xc0000005` (access violation), an older Microsoft Visual C++ runtime such as `14.36.32532.0` may be incompatible with a native dependency such as Chroma.

**Fix**:

1. Stop all MonoLight processes and back up the database and vector data.
2. Install or repair the [latest official Microsoft Visual C++ v14 x64 Redistributable](https://aka.ms/vc14/vc_redist.x64.exe). Visual Studio is not required; see [Microsoft's documentation](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).
3. Restart Windows, then start MonoLight again and verify that resumed jobs and newly created memories work correctly.

> Do not reinstall pip dependencies or delete the database or vector data to fix this issue. Never overwrite the system's `MSVCP140.dll` with a copy from a third-party site.

</details>

---

## Interface Preview

Clear chat interface and task progress display:

<p align="center">
  <img src="./docs/screenshot.png" alt="MonoLight Chat Interface" width="100%" />
</p>

Comprehensive backend management and configuration pages (model channels, knowledge bases, prompts, scheduled tasks, messaging platforms, and more):

<p align="center">
  <img src="./docs/screenshot2.png" alt="MonoLight Configuration 1" width="100%" />
</p>
<p align="center">
  <img src="./docs/screenshot3.png" alt="MonoLight Configuration 2" width="100%" />
</p>
<p align="center">
  <img src="./docs/screenshot4.png" alt="MonoLight Configuration 3" width="100%" />
</p>
<p align="center">
  <img src="./docs/screenshot5.png" alt="MonoLight Configuration 4" width="100%" />
</p>
<p align="center">
  <img src="./docs/screenshot6.png" alt="MonoLight Configuration 5" width="100%" />
</p>

Real-time logs for monitoring and troubleshooting:

<p align="center">
  <img src="./docs/screenshot7.png" alt="MonoLight Live Logs" width="100%" />
</p>

---

## Current Progress and Roadmap

**Near-term focus**: Fix remaining issues and keep improving subagent collaboration tools.

**What's next**:
- **Core capabilities**
  - [ ] **Full multimodal support**: Add audio and video uploads and interactions alongside text, images, and files.
  - [ ] **Conversational system configuration**: Change and manage system settings by chatting with the AI.
  - [ ] **Web UI analytics dashboard**: Show system status, session data, and model usage statistics.
  - [ ] **Long-term memory standard and import/export**: Define a common storage format and support importing and exporting memories in that format.
- **Integrations and extensions**
  - [ ] **Enterprise audit reports**: Use the existing dual-model audit to automatically generate and send reports, then immediately delete temporary audit data from the server to reduce the risk of tampering or exposure.
  - [ ] **QQ integration**: Add a QQ messaging adapter.

---

## Documentation and AI Agent Development Rules

- Architecture: [ARCHITECTURE.md](./ARCHITECTURE.md)
- Development guide: [DEVELOPMENT_GUIDE.md](./DEVELOPMENT_GUIDE.md)

> [!IMPORTANT]
> **AI Agent development rules**: All AI Agents contributing to this project must strictly follow these development standards and architectural principles:
> 1. Read and follow the naming conventions, code style requirements (Ruff), and testing requirements in [DEVELOPMENT_GUIDE.md](./DEVELOPMENT_GUIDE.md).
> 2. Refer to [ARCHITECTURE.md](./ARCHITECTURE.md) to ensure changes comply with the system design and module dependency rules.
> 3. Before submitting any code, ensure that both `ruff check` and `ruff format` pass.
> 4. Every added or modified test must be based strictly on the actual implementation of the target code. Before writing tests, an AI Agent must fully read and understand the relevant source code so that mocks and business flows match the real implementation. Tests based on assumptions or experience rather than the actual code are prohibited.

---

## Acknowledgements

MonoLight draws on the work of the open-source community. The following projects and communities helped shape its design:

- **[LinuxDo](https://linux.do)** - Provides cutting-edge AI knowledge and inspiration.
- **[New API](https://github.com/QuantumNous/new-api)** - Inspired MonoLight's **model channel routing and multi-model scheduling**.
- **[AstrBot](https://github.com/AstrBotDevs/AstrBot)** - Inspired MonoLight's approach to **using the knowledge base as a tool and integrating messaging platforms**.

Thanks to the open-source community for exploring and sharing.

## License

MonoLight is licensed under the [MIT License](./LICENSE) starting with the version at commit `5909b97e4b4e0af055116f861f8e7519e17cd43f` (inclusive). Earlier versions retain their original licenses.
