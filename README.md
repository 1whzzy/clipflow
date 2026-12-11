# 短视频带货剪辑助手 AI 平台 V2.0

Turns a product and its footage into a finished vertical selling video for Douyin. People confirm the plan (optional) and review the video; the system does the rest.

| Folder | What |
|---|---|
| `clipflow/` | V2.0 workflow on LangGraph + LangChain: 18 nodes, 8 agents. Start with [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). |
| `foundation/` | The base platform: tasks, separate worker processes, leases, human review and resume, status, delivered files. Design: [docs/PLATFORM_DESIGN.md](docs/PLATFORM_DESIGN.md) |
| `workflows/` | Workflows that run on the platform: `clip` (Clipflow behind an adapter), `ingest` (a replay or product footage into the material library), `report` (a model drafts a document, a person reviews it) and `echo` (a tiny one for tests) |
| `tests/` | 229 tests: Clipflow on fakes built from a real run, the platform against Postgres (one suite run unchanged on every workflow), crash-safe rendering with the real ffmpeg |
| `pilot/` | The working slice-mode prototype (`run_job.py`), to be wrapped by `clipflow/workers/pilot.py` |
| `config.yaml` | Paths, output spec and the rule library |
| `products/`, `jobs/` | Product sheets and prototype job files |

## 成片效果展示

**檀色迟昏 · 色卡优化版** · 约 36 秒 · 1080 × 1920

[查看展示页](https://github.com/1whzzy/clipflow/releases/tag/demo-tanse-chihun-1210) · [下载 MP4](https://github.com/1whzzy/clipflow/releases/download/demo-tanse-chihun-1210/tanse-chihun-demo.mp4)

## Setup

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in the gateway and database values. Never commit `.env`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Run a real job

```powershell
.\.venv\Scripts\python.exe -m clipflow.run jobs\示例裤A-001.yaml
```

Answers each pause in the terminal (`--auto` for a scripted smoke test). With Postgres running, `--stop-at-pause` exits at the first pause and `--thread <id>` picks the run up later, from any process. A first run on a transcribed replay takes about 6 minutes; a re-run with caches under a minute. It prints the time of each step.

## HTTP API

```powershell
.\.venv\Scripts\python.exe -m clipflow.api
```

Serves `/api/v1/runs` on http://127.0.0.1:8000; interactive docs at http://127.0.0.1:8000/docs.

## Workbench (phase 3)

```powershell
.\.venv\Scripts\python.exe -m foundation.db migrate
.\.venv\Scripts\python.exe -m foundation.dev          # API + one worker per type; open http://127.0.0.1:1118/
.\.venv\Scripts\python.exe -m workflows.batch --each 2   # many videos at once, for testing (the platform must be running)
```

The site opens on the platform's home: what waits for you, the apps, and the platform's state. Video
editing is one app (带货视频剪辑: new clip, register material, 素材库, its tasks) beside 文档起草; apps are
listed in `foundation/registry.py` (`APPS`), and the platform's name comes from `FOUNDATION_BRAND` in `.env`.

The look is a calm, document-like one (warm neutral canvas, white surfaces, one accent colour) and makes
the platform read as a home for several workflows: the sidebar has 新建任务, 首页 / 我的待办 / 全部任务, the
apps (each with its own colour and its waiting count, plus a "更多应用接入中" slot) and the recent tasks; the
home page starts with "今天要做什么？" and one card per app. All plain files in `foundation/web/`, no build.

The video app is made for the business team to use at a glance: plain words (no shot types, versions,
LUFS or task ids), one big button for the expected next step, and detail only when asked for. It follows
the spec's user flow (V2.0 需求规格 3.1, 5.2–5.5): a person acts only at submit, 确认方案 (can be switched
off) and 审核成片.

- **The app's page**: one big "剪一条新视频" button, "等你处理" (what needs you, in words: 等你确认方案 /
  等你审核成片 …) and "最近的视频". The full task list with filters is one link away (`#/app/video/all`);
  素材库 and 登记新素材 are small links at the bottom.
- **剪一条新视频**: three questions: 卖哪一款 (suggestions from the library), 从哪里剪 (直播回放 / 商品实拍;
  the replay is found automatically, "换一场" picks one from the library's registered replays via
  `GET /api/v1/library/assets?kind=replay&product=…`; for 商品实拍 an optional voice-over script and a
  "这是定稿" tick), 剪多长 (短 / 中 / 长). Everything else is under 更多选项.
- **A video's page**: four steps (提交 → 确认方案 → 审核成片 → 完成) and one big status card in plain words
  ("在挑主播讲得最好的话…", "一般 3–5 分钟"); when done, the video and a big "下载视频" button. The
  processing log is folded away.
- **确认方案** reads like a script: numbered lines and their length, a one-line verdict, problems shown on
  their line (red = must fix, amber = please look), notes folded away. Click a line to change its
  subtitle, swap the picture or delete it. The big button is "确认，开始出片"; once something is
  changed it becomes "按修改重新生成（N 处）". Open warnings ask for a one-line reason only when you
  confirm; "不做这条了" (with a reason) is a small link.
- **审核成片**: the video in a phone frame; "这条视频可以交付吗？" with one check line and a big "没问题，
  交付" button; clicking a line jumps the video there and opens its edits (subtitle, picture, cut points
  with ± 0.5 s buttons up to ±2 s, delete). Only the changed shots are re-rendered.

Other workflows keep the conversation view (your request on the right, the agent's steps as collapsible
rows, its questions as approval cards, its files at the end):

- **找不到商品** (a clip task's extra question): give a rough time range in the replay, or cancel.
- **审核文档** (`report`): approve, edit the text, write comments and have it rewritten, or reject;
  the approved text downloads as Markdown.
- **确认入库片段** (`ingest`): where a replay sells which product, with the anchor's own words; play
  each from its start, correct times or products, drop or add segments, then confirm.
- **素材库**: pick a product and get every processed segment of it, with its file and time range.

Any other workflow gets a new-task form drawn from its input model and the generic review pages.

### 飞书扫码登录

1. 在飞书开放平台创建企业自建应用，开启网页应用，将工作台地址设为员工能访问的 HTTPS 地址。
2. 在「安全设置 → 重定向 URL」登记该地址加上 `/api/v1/auth/feishu/callback`。发布应用并把可用范围设为参与试点的员工。
3. 在项目的本机 `.env` 填写 `FOUNDATION_FEISHU_APP_ID`、`FOUNDATION_FEISHU_APP_SECRET`、
   `FOUNDATION_FEISHU_TENANT_KEY` 和 `FOUNDATION_FEISHU_REDIRECT_URI`。回调地址须与飞书登记的地址一致。
4. 执行 `python -m foundation.db migrate`，重启工作台 API。服务继续监听本机，员工通过公司 HTTPS 反向代理访问该服务。
   验收时用与回调同源的网址打开工作台，手机飞书扫码确认。仅本机联调时可配置 HTTP 回环地址，前提是飞书后台接受该地址。

[飞书二维码 SDK 接入文档](https://open.feishu.cn/document/common-capabilities/sso/web-application-sso/qr-sdk-documentation)

登录会话有效期为 8 小时，退出后立即失效。任务、审核和上传的署名使用飞书姓名。已登录的试点员工共享任务、素材和成片，
适用于同一组内协作，部门、角色和逐条资源授权需单独配置。当前工作流表单还包括服务器本地路径入口，
部署给试点人员前需确认可访问的素材目录和服务进程的文件权限。
四项飞书配置全空时，工作台保留原有的本机调试方式。

## Knowledge base (RAG)

```powershell
.\.venv\Scripts\python.exe -m clipflow.knowledge import      # the two reference libraries (.xlsx in this folder)
.\.venv\Scripts\python.exe -m clipflow.knowledge index       # embed what has no vector yet (GPU)
.\.venv\Scripts\python.exe -m clipflow.knowledge search "显瘦不卡裆" --product 温润素言
.\.venv\Scripts\python.exe -m clipflow.knowledge search "开头怎么抓人" --cases --category 裤子
.\.venv\Scripts\python.exe -m clipflow.knowledge stats
```

Two kinds of documents, in Postgres (schema `library`, migration 004) with pgvector:

- **sentences**: what anchors said about each product in our replays, one row per sentence (see
  Material library below). Embedded as soon as a replay is filed.
- **cases**: the team's reference libraries, one row per top video: 爆款拆解素材库 (hook type and copy,
  selling points, scene, pain point, script, GMV) and 优秀切片文案库 (opening copy and its type, IP,
  GMV). Cleaned on import: template, empty and "视频丢失" rows dropped, links and GMV made plain, hook
  types normalized; who recorded a row is not kept. 855 of 1,168 rows are usable.

**Retrieval** is hybrid: by meaning (multilingual-e5-large vectors, computed on this machine's GPU,
HNSW index) and by wording (pg_trgm), merged by reciprocal rank fusion, with filters (product, topic,
stands on its own; category, hook type) inside both searches. `GET /api/v1/library/search?q=…&kind=
sentence|case` serves it to the workbench.

**Generation** uses it in every clip run: 卖点匹配 gets the most similar top videos of the category as
evidence it may cite (`case:…`), and 脚本生成 (slice mode) gets the category's best-selling openings as
style references for picking the anchor's own opening line (prompt `select_quotes.v3`). Without the
database or before the import, runs go on without references.

Postgres runs from `docker/postgres/Dockerfile` (the official postgres:18 plus pgvector), not a
prebuilt pgvector image: those carry another Postgres minor version or OS than the data.

## Material library (phase 4)

New replays, footage and product sheets are picked up by themselves: `python -m foundation.dev` runs the
intake watcher (`workflows/watch.py`, see `docs/INTAKE.md`) next to the workers. By hand:

```powershell
.\.venv\Scripts\python.exe -m workflows.watch --once --dry-run          # what the watcher would file now
.\.venv\Scripts\python.exe -m clipflow.library migrate                 # the library's tables (schema `library`)
.\.venv\Scripts\python.exe -m clipflow.library assess                  # judge voice and picture of filed sentences
.\.venv\Scripts\python.exe -m clipflow.library stale                   # products whose sheet changed since `prepare`
.\.venv\Scripts\python.exe -m workflows.ingest scan material            # register every new or changed file
.\.venv\Scripts\python.exe -m workflows.ingest scan material --every 600  # keep watching the folder
.\.venv\Scripts\python.exe -m workflows.ingest scan material --no-review --again kb1  # everything again, no review
.\.venv\Scripts\python.exe -m clipflow.library find 温润素言              # what the library has for a product
.\.venv\Scripts\python.exe -m clipflow.library sentences 温润素言         # its sentences, with their topic
.\.venv\Scripts\python.exe -m clipflow.library split                     # split replays filed before sentences existed
```

Or upload a file in the workbench (新建任务 → 素材入库 → 上传文件): it is sent in chunks and resumes after
a dropped connection. `material/<款名>/<颜色>/*.mov` is product footage; any other video is a replay, searched for every
product in `products/`. A replay's segments wait for a person to confirm them (确认入库片段); footage
is filed at once. `--no-review` files replays without a person (unconfirmed, still used by clip runs when no
confirmed stretch exists); `--again <tag>` processes every file once more (e.g. after new product sheets).
Footage is queued ahead of replays (priority 10): it takes seconds, and a replay's voice-only lines need it.
For more throughput, start extra workers: `python -m foundation.worker --types ingest` (one task each).

Once confirmed, each selling stretch is filed **sentence by sentence** (the knowledge base's sentence
library, table `library.sentences`): the stretch's clauses are cleaned (repeats dropped, gaps in the
word timestamps filled from the line transcript), the 逐句筛选 task of 商品定位 joins them into sentences
(Whisper gives commas, not full stops) and labels each one, and only the sentences about this product
are kept, each with a topic (开场引入, 痛点, 面料, 版型, 颜色, 尺码, 上身效果, 搭配场景, 做工细节, 价格优惠,
促单, 其他) and whether it stands on its own. Chat, comments and other items are skipped and counted.
`GET /api/v1/library/sentences?product=…&topic=…&complete=true` lists them with file and time range.
Each kept sentence also gets a **picture verdict** from the frames under it (画面理解, 2 s grid):
`good` (product clearly in view), `ok` (partly), `bad` = voice only (product mostly out of view, or the
frame shows a distraction from `picture_distractions` in config.yaml: eating, the phone …), `unknown`.
A bad picture never drops a sentence. Sentences only about price, links, stock or "buy now"
(topic 价格优惠 / 促单) are left out; one that also explains a feature is tagged by that feature and kept. So the reviewer only checks *which product* and *when*, not the
picture (the confirm page says so). `search --on-screen` / `on_screen=true` keeps only good and ok.
On the 11.10 (2) replay: 10 stretches → 169 sentences kept (32 good, 107 ok, 30 voice only), 49
skipped, in about 3 minutes. Clip runs then use the confirmed segments and the tagged footage. Design: §14 of
[docs/PLATFORM_DESIGN.md](docs/PLATFORM_DESIGN.md).

To click through the pages without the model gateway, `.\.venv\Scripts\python.exe tests\workbench_demo.py [some.mp4]`
runs Clipflow on its test fakes on http://127.0.0.1:8101/ (product 示例裤A), and `report` with a stand-in
for the model.

**运行状态** shows each queue, which worker processes are alive, and plain warnings (e.g. clip tasks
queued but no clip worker running); the browser tab shows how many tasks wait for review. It also
checks disk space, the model gateway and the GPU every 5 minutes. `foundation.dev` restarts any process
that crashes. Old uploads: `.\.venv\Scripts\python.exe -m foundation.ops cleanup` lists them, `--apply`
removes them.

Database backup (keeps the newest 14; files are not included), and a check that a backup restores. On this
workstation the scheduled task `clipflow-backup` runs it every night at 02:00 (log: `backups/backup.log`).

```powershell
.\.venv\Scripts\python.exe -m foundation.ops backup
.\.venv\Scripts\python.exe -m foundation.ops restore-test backups\clipflow-db-<date>.dump
```

Put your name in "我的名字" (top right): it is recorded with every review. There is no login yet; the
server listens on this machine only. Login and access control come before editors use it from their
own computers.

## Platform (phase 1)

Postgres must be running (below). `migrate` creates or upgrades the tables; then two processes:

```powershell
.\.venv\Scripts\python.exe -m foundation.db migrate
.\.venv\Scripts\python.exe -m foundation.worker --types clip,echo
.\.venv\Scripts\python.exe -m foundation.api          # http://127.0.0.1:1118/docs
```

A clip task's input is a Clipflow `RunRequest` without `run_id` (the task id is used); it pauses at
`confirm_plan` and `review_video` (and at `needs_input` if the product isn't found in the replay).

- `POST /api/v1/tasks {"workflow_type": "echo", "input": {"text": "…", "review": true}}`, then `GET /api/v1/tasks/{id}`.
- A waiting task shows its question in `waiting_for`; answer with
  `POST /api/v1/tasks/{id}/decisions {"waitpoint_id": "…", "body": {"verdict": "approve", "version": 1}}`.
  An answer to an old question gives 409; one that doesn't fit gives 422.
- Tables live in their own Postgres schema (`foundation`, or `FOUNDATION_SCHEMA`); tests use a throwaway one.

## Database (for saved runs)

```powershell
docker compose up -d
```
```powershell
.\.venv\Scripts\python.exe pilot\scripts\check_db.py
```
