// 剪辑工作台: the platform's web client. Plain JS, no build step, no outside requests (works on an offline
// company network); talks only to /api/v1 on the same server. The layout follows Yuxi's web client
// (github.com/xerrors/Yuxi, MIT): a sidebar with recent tasks, and each task shown as a conversation with
// the agent, its questions to you as approval cards.
"use strict";

const $app = document.getElementById("app");
const STATUS = { pending: "排队中", running: "运行中", waiting: "待审核", succeeded: "已完成", failed: "失败",
  cancelled: "已取消" };
const OUTCOME = { delivered: "已交付", rejected_by_reviewer: "已驳回", cancelled_by_reviewer: "已取消",
  stopped: "已停止（有必须修改的问题）", cancelled: "已取消" };
const WORKFLOW = {};  // type → the name people see; filled from /workflows (each workflow's `label`)
let APPS = [];  // the platform's apps (registry.APPS): each groups the workflows and pages of one business job
let PLATFORM = { name: "智能工作平台", tagline: "" };
async function loadLabels() {
  try { (await api("GET", "/workflows")).forEach(w => { WORKFLOW[w.type] = w.label || w.type; }); }
  catch { /* the list still shows the type */ }
  try { const r = await api("GET", "/apps"); APPS = r.apps; PLATFORM = r.platform; }
  catch { /* no apps: the home page shows the workflows' tasks only */ }
}
const KEY = { needs_input: "找不到商品：请给时段", confirm_plan: "确认分镜", review_video: "审核成片",
  approve_text: "审核文案", approve_draft: "审核文档", confirm_segments: "确认入库片段" };
const SHOT = { look_full: "全身", look_half: "半身", detail_fit: "上身细节", detail_fabric: "面料细节",
  talking_head: "主播近景", hanging: "挂拍", flat_lay: "平铺", other: "其他" };
const QUALITY = { good: "清楚", ok: "一般", bad: "差" };
const PURPOSE = { hook: "开头钩子", selling_point: "卖点", proof: "证明", price: "价格", cta: "引导下单",
  ending: "结尾" };
const STEP = { intake: "接收任务", route_mode: "判断模式", transcribe: "语音转写", locate_product: "定位商品讲解",
  refine_words: "逐字对齐", look: "理解画面", select_quotes: "挑选主播原话", prepare_script: "整理口播脚本",
  storyboard: "生成分镜", match_assets: "匹配素材", auto_review: "自动审核", confirm_plan: "确认分镜",
  tts: "配音", build_timeline: "排时间线", render: "渲染", qc: "质检", review_video: "审核成片", deliver: "交付",
  slice_front: "切片前处理" };
function step(s) {
  if (!s) return "";
  if (s.startsWith("waiting: ")) return "等待审核：" + (KEY[s.slice(9)] || s.slice(9));
  return STEP[s] || s;
}
const VERDICT = { approve: "批准", edit: "修改", revise: "按意见重写", reject: "驳回", provide_range: "给出时段",
  cancel: "取消" };
const ERROR_KIND = { step_error: "步骤出错", timeout: "超时", worker_lost: "执行进程失联", bad_version: "版本不符",
  bad_output: "交付文件缺失" };
const FLOW_ICON = { clip: "video", report: "doc", ingest: "library", echo: "spark" };
// Each app has its own colour; its workflows share it (tiles, pills, the task page's avatar).
const APP_TONE = { video: "coral", docs: "indigo", selftest: "slate" };
const FLOW_TONE = { clip: "coral", ingest: "coral", report: "indigo", echo: "slate" };
function toneOf(app) { return APP_TONE[app?.id] || "clay"; }
function flowTone(type) {
  return FLOW_TONE[type] || toneOf(APPS.find(a => a.workflows.some(w => w.type === type)));
}
function tile(iconName, tone, size = "") {
  return `<span class="tile ${size}" data-tone="${esc(tone)}">${icon(iconName)}</span>`;
}
// What a person does next on a task, by where it stands (spec 5.3: 确认、审核、补充、下载、查看).
const NEXT = { confirm_plan: "确认方案", review_video: "审核成片", needs_input: "补充时段", confirm_segments: "确认片段",
  approve_text: "审核", approve_draft: "审核文档" };
function nextAction(t) {
  if (t.status === "waiting") return NEXT[(t.current_step || "").replace("waiting: ", "")] || "去处理";
  if (t.status === "succeeded") return t.outcome === "delivered" ? "下载" : "查看";
  if (t.status === "failed") return "查看原因";
  return "";
}

let timer = null;          // the page's refresh loop
let shown = "";            // what the detail page last drew, so a refresh doesn't wipe a review in progress

// ---- icons (drawn in the style of Lucide, which Yuxi uses: 24-unit grid, 2-unit round strokes) -----

const ICONS = {
  pen: '<path d="M12 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/><path d="M18.4 2.6a2.1 2.1 0 0 1 3 3L12 15l-4 1 1-4Z"/>',
  list: '<rect width="8" height="4" x="8" y="2" rx="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="M12 11h4M12 16h4M8 11h.01M8 16h.01"/>',
  library: '<rect width="8" height="18" x="3" y="3" rx="1"/><path d="M7 3v18"/><path d="M20.4 18.9c.2.5-.1 1.1-.6 1.3l-1.9.7c-.5.2-1.1-.1-1.3-.6L11.1 5.1c-.2-.5.1-1.1.6-1.3l1.9-.7c.5-.2 1.1.1 1.3.6Z"/>',
  activity: '<path d="M22 12h-2.5a2 2 0 0 0-1.9 1.5l-2.4 8.3a.3.3 0 0 1-.5 0L9.2 2.2a.3.3 0 0 0-.5 0L6.4 10.5A2 2 0 0 1 4.5 12H2"/>',
  panel: '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M9 3v18"/>',
  check: '<path d="M20 6 9 17l-5-5"/>',
  loader: '<path d="M21 12a9 9 0 1 1-6.2-8.6"/>',
  chev: '<path d="m6 9 6 6 6-6"/>',
  spark: '<path d="M9.9 15.5A2 2 0 0 0 8.5 14l-6.1-1.6a.5.5 0 0 1 0-1L8.5 10A2 2 0 0 0 9.9 8.5l1.6-6.1a.5.5 0 0 1 1 0L14 8.5a2 2 0 0 0 1.5 1.4l6.1 1.6a.5.5 0 0 1 0 1L15.5 14a2 2 0 0 0-1.5 1.5l-1.6 6.1a.5.5 0 0 1-1 0z"/>',
  video: '<path d="m16 13 5.2 3.5a.5.5 0 0 0 .8-.4V7.9a.5.5 0 0 0-.8-.4L16 10.5"/><rect x="2" y="6" width="14" height="12" rx="2"/>',
  doc: '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4M10 9H8M16 13H8M16 17H8"/>',
  file: '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/>',
  download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5M12 15V3"/>',
  alert: '<circle cx="12" cy="12" r="10"/><path d="M12 8v4M12 16h.01"/>',
  hand: '<path d="M18 11V6a2 2 0 0 0-4 0v5M14 10V4a2 2 0 0 0-4 0v2M10 10.5V6a2 2 0 0 0-4 0v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.9-5.9-2.3l-3.6-3.6a2 2 0 0 1 2.8-2.8L7 15"/>',
  clock: '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
  retry: '<path d="M3 12a9 9 0 1 0 9-9 9.8 9.8 0 0 0-6.7 2.7L3 8"/><path d="M3 3v5h5"/>',
  stop: '<circle cx="12" cy="12" r="10"/><rect x="9" y="9" width="6" height="6" rx="1"/>',
  up: '<path d="m5 12 7-7 7 7M12 19V5"/>',
  x: '<path d="M18 6 6 18M6 6l12 12"/>',
  home: '<path d="M15 21v-8a1 1 0 0 0-1-1h-4a1 1 0 0 0-1 1v8"/><path d="M3 10a2 2 0 0 1 .7-1.5l7-6a2 2 0 0 1 2.6 0l7 6a2 2 0 0 1 .7 1.5v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
  arrow: '<path d="M5 12h14M12 5l7 7-7 7"/>',
  grid: '<rect width="7" height="7" x="3" y="3" rx="1"/><rect width="7" height="7" x="14" y="3" rx="1"/><rect width="7" height="7" x="14" y="14" rx="1"/><rect width="7" height="7" x="3" y="14" rx="1"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  inbox: '<path d="M22 12h-6l-2 3h-4l-2-3H2"/><path d="M5.5 5.1 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.5-6.9A2 2 0 0 0 16.8 4H7.2a2 2 0 0 0-1.7 1.1z"/>',
  play: '<path d="M6 4l14 8-14 8z"/>',
  edit: '<path d="M12 20h9"/><path d="M16.4 3.6a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/>',
  scissors: '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M20 4 8.1 15.9M14.5 14.5 20 20M8.1 8.1 12 12"/>',
  film: '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M7 3v18M17 3v18M3 7.5h4M3 12h18M3 16.5h4M17 7.5h4M17 16.5h4"/>',
  upload: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5M12 3v12"/>',
  shield: '<path d="M20 13c0 5-3.5 7.5-7.7 9a1 1 0 0 1-.6 0C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.2-2.7a1.2 1.2 0 0 1 1.6 0C14.5 3.8 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
  layers: '<path d="m12.8 2.2 8.6 3.9a1 1 0 0 1 0 1.8l-8.6 3.9a2 2 0 0 1-1.6 0L2.6 7.9a1 1 0 0 1 0-1.8l8.6-3.9a2 2 0 0 1 1.6 0Z"/><path d="m22 17.6-9.2 4.2a2 2 0 0 1-1.6 0L2 17.6M22 12.6l-9.2 4.2a2 2 0 0 1-1.6 0L2 12.6"/>',
};
function icon(name, cls = "") {
  return `<svg class="icon ${cls}" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name] || ""}</svg>`;
}
function paintIcons(root = document) {
  root.querySelectorAll("[data-icon]").forEach(el => {
    if (el.tagName === "I") el.outerHTML = icon(el.dataset.icon); else el.innerHTML = icon(el.dataset.icon);
  });
}

// ---- helpers ------------------------------------------------------------------------------------

function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;",
    "'": "&#39;" }[c]));
}
function when(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return d.toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
    second: "2-digit" });
}
function secs(ms) { return (ms / 1000).toFixed(1) + " 秒"; }
function clock(ms) {  // 1:02:03 (what the time fields accept back)
  const s = Math.round(ms / 1000);
  return `${Math.floor(s / 3600)}:${String(Math.floor(s / 60) % 60).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}
function badge(status) { return `<span class="badge ${esc(status)}">${esc(STATUS[status] || status)}</span>`; }
function me() { return document.getElementById("me").value.trim(); }
function hash(text) {  // short and stable: the same answer sent twice is one decision
  let h = 5381;
  for (let i = 0; i < text.length; i++) h = (h * 33 + text.charCodeAt(i)) >>> 0;
  return h.toString(36) + text.length.toString(36);
}
function uid() { return (crypto.randomUUID && crypto.randomUUID()) || String(Date.now()) + Math.random(); }

function toast(msg, bad = false) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.className = bad ? "bad" : "";
  t.hidden = false;
  clearTimeout(toast.h);
  toast.h = setTimeout(() => { t.hidden = true; }, bad ? 9000 : 3500);
}

async function api(method, path, body) {
  const r = await fetch("/api/v1" + path, { method, headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined });
  const data = r.headers.get("content-type")?.includes("json") ? await r.json() : null;
  if (r.status === 401 && employee) location.reload();
  if (!r.ok) throw { status: r.status, detail: data?.detail ?? data ?? r.statusText };
  return data;
}

function problem(e) {
  const d = e.detail;
  if (Array.isArray(d)) return d.map(x => `${(x.loc || []).join(".")}: ${x.msg}`).join("；");
  if (d && typeof d === "object") return d.message || JSON.stringify(d);
  return String(d ?? e);
}

function title(t) {
  if (t.title) return t.title;  // the workflow's own short name (from the API)
  const i = t.input || {};
  const first = i.product_id || i.product?.name || i.topic || i.title || i.text
    || (i.path ? i.path.split(/[\\/]/).pop() : "") || "";
  return first ? String(first).slice(0, 24) : t.id;
}

// ---- router and the sidebar -------------------------------------------------------------------------

function route() {
  clearInterval(timer);
  shown = "";
  const h = location.hash || "#/";
  const inApp = APPS.find(a => h === "#/app/" + a.id || (a.pages || []).some(pg => h.startsWith("#/" + pg.route)));
  document.querySelectorAll("[data-nav], .app-nav [data-app]").forEach(a => a.classList.toggle("active",
    (a.dataset.nav === "new" && h.startsWith("#/new")) || (a.dataset.nav === "home" && (h === "#/" || h === ""))
    || (a.dataset.nav === "tasks" && h === "#/tasks") || (a.dataset.nav === "todo" && h === "#/todo")
    || (a.dataset.nav === "status" && h === "#/status") || (!!a.dataset.app && a.dataset.app === inApp?.id)));
  $app.parentElement.scrollTop = 0;
  if (window.innerWidth < 760) layout.classList.add("collapsed");  // phones: the sidebar folds away after a tap
  drawSessions();
  if (h.startsWith("#/new")) return newTask(decodeURIComponent(h.slice("#/new/".length)) || null);
  if (h === "#/tasks") return list();
  if (h === "#/todo") return todo();
  if (h === "#/status") return statusPage();
  if (h.startsWith("#/app/")) return appPage(decodeURIComponent(h.slice("#/app/".length)));
  if (h.startsWith("#/library")) return libraryPage(decodeURIComponent(h.slice("#/library/".length)));
  const m = h.match(/^#\/task\/([\w-]+)/);
  if (m) return detail(m[1]);
  return home();
}

// The apps in the sidebar (the ones meant for people; hidden ones are tools for whoever runs the platform).
function drawApps() {
  const waitingOf = a => (health?.queues || []).filter(q => a.workflows.some(w => w.type === q.type))
    .reduce((n, q) => n + q.waiting, 0);
  document.getElementById("app-nav").innerHTML = APPS.filter(a => !a.hidden).map(a =>
    `<a class="nav-item" href="#/app/${esc(a.id)}" data-app="${esc(a.id)}" title="${esc(a.name)}">
      ${tile(a.icon || "spark", toneOf(a), "sm")}<span class="nav-text">${esc(a.name)}</span>
      <span class="nav-count">${waitingOf(a) || ""}</span></a>`).join("")
    + `<span class="nav-item more-apps" title="更多业务应用会陆续接入">${tile("plus", "slate", "sm")}
      <span class="nav-text">更多应用接入中</span></span>`;
  const h = location.hash || "#/";
  const inApp = APPS.find(a => h === "#/app/" + a.id || (a.pages || []).some(pg => h.startsWith("#/" + pg.route)));
  document.querySelectorAll(".app-nav [data-app]").forEach(a => a.classList.toggle("active", a.dataset.app === inApp?.id));
}

// Recent tasks in the sidebar, like Yuxi's conversation list: what waits for you first.
let sessions = [];
async function refreshSessions() {
  try {  // every task waiting for a person, however old, plus the most recent ones
    const [waiting, recent] = await Promise.all([api("GET", "/tasks?status=waiting&limit=50"), api("GET", "/tasks?limit=30")]);
    sessions = [...waiting, ...recent.filter(r => !waiting.some(w => w.id === r.id))];
  } catch { return; }
  drawSessions();
}
function drawSessions() {
  const box = document.getElementById("sessions");
  if (!box) return;
  const current = (location.hash.match(/^#\/task\/([\w-]+)/) || [])[1];
  const order = { waiting: 0, running: 1, pending: 2 };
  const rows = [...sessions].sort((a, b) => (order[a.status] ?? 3) - (order[b.status] ?? 3)
    || (b.created_at > a.created_at ? 1 : -1)).slice(0, 30);
  box.innerHTML = rows.map(r => `<a class="session-item ${r.id === current ? "active" : ""}" href="#/task/${esc(r.id)}"
      title="${esc(STATUS[r.status] || r.status)} · ${esc(r.id)}">
      <span class="dot ${esc(r.status)}"></span><span class="session-title">${esc(title(r))}</span>
      <span class="session-kind ${r.status === "waiting" ? "waiting" : ""}">${r.status === "waiting" ? esc(nextAction(r))
        : esc(WORKFLOW[r.workflow_type] || r.workflow_type)}</span></a>`).join("")
    || `<div class="session-empty">还没有任务</div>`;
}

function pageHeader(titleText, subtitle = "", actions = "", crumbs = "") {
  return `<header class="page-head"><div class="titles">${crumbs ? `<nav class="crumbs crumbs-strong" aria-label="位置">${crumbs}</nav>` : ""}
    <div class="title-row"><h1>${titleText}</h1></div>${subtitle ? `<div class="subtitle">${subtitle}</div>` : ""}</div>
    ${actions ? `<div class="head-actions">${actions}</div>` : ""}</header>`;
}
function appOf(type) { return APPS.find(a => a.workflows.some(w => w.type === type)); }
function crumbsFor(type) {
  const app = appOf(type);
  return `<a href="#/">首页</a><span class="sep">/</span>`
    + (app && !app.hidden ? `<a href="#/app/${esc(app.id)}">${esc(app.name)}</a><span class="sep">/</span>` : "");
}
// A breadcrumb menu (the tool switcher) closes when you click anywhere else.
document.addEventListener("click", e => {
  document.querySelectorAll("details.crumb-menu[open]").forEach(d => { if (!d.contains(e.target)) d.open = false; });
});

// ---- task lists ---------------------------------------------------------------------------------

// One row per task: what it is, where it stands, and the one thing to do next. Tasks that wait for a
// person come first (spec 5.3).
function taskRows(rows) {
  const order = { waiting: 0, failed: 1, running: 2, pending: 3 };
  const sorted = [...rows].sort((a, b) => (order[a.status] ?? 9) - (order[b.status] ?? 9)
    || (b.created_at > a.created_at ? 1 : -1));
  return `<div class="task-cards">${sorted.map(r => {
    const act = nextAction(r);
    const sub = r.status === "succeeded" ? (OUTCOME[r.outcome] || r.outcome)
      : r.status === "failed" ? (ERROR_KIND[r.error_kind] || r.error_kind) + "：任务停下了"
      : r.status === "pending" ? "排队中" : step(r.current_step) || "开始执行";
    return `<div class="task-row ${r.status === "waiting" ? "mine" : ""}" data-id="${esc(r.id)}">
      ${tile(FLOW_ICON[r.workflow_type] || "spark", flowTone(r.workflow_type), "sm")}
      <div class="main"><div class="t">${esc(title(r))}</div>
        <div class="s">${esc(WORKFLOW[r.workflow_type] || r.workflow_type)} · ${esc(sub)}${r.created_by ? " · " + esc(r.created_by) : ""}</div></div>
      ${badge(r.status)}<span class="when wide-only">${when(r.created_at)}</span>
      <span class="act">${act ? `<button class="small ${r.status === "waiting" ? "accent" : ""}">${esc(act)}</button>` : ""}</span></div>`;
  }).join("")}</div>`;
}

let filter = "";
async function list() {
  return taskPage({ heading: "全部任务", subtitle: "平台上所有应用的任务。需要你处理的排在最前。",
    actions: `<a href="#/new"><button class="primary">${icon("plus")}新建任务</button></a>` });
}
async function todo() {
  return taskPage({ heading: "我的待办", subtitle: "等你确认方案、审核成片或补充信息的任务。", fixed: "waiting",
    actions: `<a href="#/new"><button>${icon("plus")}新建任务</button></a>` });
}

// A page with a header, optional content above, and the tasks (of `types`, or all) with a status filter.
async function taskPage({ heading, subtitle, actions, types = null, before = "", crumbs = "", fixed = null }) {
  async function draw() {
    let rows;
    const f = fixed ?? filter;
    const q = "/tasks?limit=100" + (f ? "&status=" + f : "") + (types ? "&workflow_type=" + types.join(",") : "");
    try { rows = await api("GET", q); }
    catch (e) { $app.innerHTML = pageHeader(heading) + `<div class="page-body"><div class="box bad">读取任务失败：${esc(problem(e))}</div></div>`; return; }
    const waiting = (health?.queues || []).filter(x => !types || types.includes(x.type)).reduce((n, x) => n + x.waiting, 0);
    const tabs = fixed ? "" : `<div class="tabs">${[["", "全部"], ["waiting", "待我处理"], ["running", "进行中"], ["pending", "排队中"],
        ["succeeded", "已完成"], ["failed", "失败"], ["cancelled", "已取消"]]
      .map(([v, l]) => `<button data-f="${v}" class="${v === filter ? "on" : ""}">${l}${v === "waiting" && waiting
        ? `<span class="count">${waiting}</span>` : ""}</button>`).join("")}</div>`;
    $app.innerHTML = `<div class="page">
      ${pageHeader(heading, subtitle, actions, crumbs)}
      <div class="page-body">
        ${problems().map(w => `<div class="box bad">${icon("alert")} ${esc(w.message)} · <a href="#/status">运行状态</a></div>`).join("")}
        ${before}${tabs}
        ${rows.length ? taskRows(rows) : `<div class="empty">${icon(fixed ? "check" : "inbox")}${fixed ? "没有等你处理的任务。"
          : `没有${f ? "这个状态的" : ""}任务。`}</div>`}
      </div></div>`;
    $app.querySelectorAll("[data-f]").forEach(b => b.onclick = () => { filter = b.dataset.f; draw(); });
    $app.querySelectorAll(".task-row[data-id]").forEach(tr => tr.onclick = () => { location.hash = "#/task/" + tr.dataset.id; });
  }
  await draw();
  timer = setInterval(draw, 4000);
}

// ---- the platform's home: start something, what waits for you, the apps --------------------------

function appStats(types) {
  const qs = (health?.queues || []).filter(x => types.includes(x.type));
  return { busy: qs.reduce((n, x) => n + x.running + x.pending, 0), waiting: qs.reduce((n, x) => n + x.waiting, 0) };
}
// What each app's first step is called on the home page's starter (falls back to the app's name).
const START = { video: ["剪一条带货视频", "直播切片或素材带货"], docs: ["起草一份文档", "给主题和要点，AI 起草"] };

async function home() {
  async function draw() {
    if (!health) await refreshHealth();
    let waiting = [];
    try { waiting = await api("GET", "/tasks?status=waiting&limit=8"); } catch { /* shown as nothing waiting */ }
    const hour = new Date().getHours();
    const hello = hour < 11 ? "上午好" : hour < 18 ? "下午好" : "晚上好";
    const alive = (health?.workers || []).filter(w => w.alive).length;
    const failing = (health?.checks || []).filter(c => !c.ok).length + problems().length;
    const apps = APPS.filter(a => !a.hidden);
    $app.innerHTML = `<div class="home-page">
      <div class="hero"><h1>${hello}${me() ? "，" + esc(me()) : ""}</h1><p>${esc(PLATFORM.tagline || "")}</p></div>
      ${problems().map(w => `<div class="box bad">${icon("alert")} ${esc(w.message)} · <a href="#/status">运行状态</a></div>`).join("")}
      <div class="starter"><div class="starter-q">今天要做什么？</div><div class="starter-apps">
        ${apps.map(a => {
          const [t, d] = START[a.id] || [a.name, a.workflows.map(w => w.label).join(" · ")];
          return `<a class="starter-app" data-tone="${toneOf(a)}" href="#/new/${esc(a.workflows[0].type)}">
            ${tile(a.icon || "spark", toneOf(a))}<div><div class="t">${esc(t)}</div><div class="d">${esc(d)}</div></div></a>`;
        }).join("")}</div></div>
      ${waiting.length ? `<section><h2 class="section-title">${icon("inbox")}等你处理<span class="count-pill">${waiting.length}</span>
          <a class="link" href="#/todo">全部待办</a></h2>
        <div class="todo-list">${waiting.map(r => `<a class="todo-row" href="#/task/${esc(r.id)}">
          ${tile(FLOW_ICON[r.workflow_type] || "spark", flowTone(r.workflow_type), "sm")}
          <div class="todo-main"><div class="todo-title">${esc(title(r))}</div>
            <div class="todo-step">${esc(WORKFLOW[r.workflow_type] || r.workflow_type)} · ${when(r.updated_at)}</div></div>
          <span class="todo-action">${esc(nextAction(r))}</span>${icon("arrow")}</a>`).join("")}
        </div></section>` : ""}
      <section><h2 class="section-title">${icon("grid")}应用<span class="section-hint">每个应用是一类业务工作流，都在这个平台上运行</span></h2>
        <div class="app-grid">
        ${apps.map(a => {
          const st = appStats(a.workflows.map(w => w.type));
          return `<div class="app-card" data-app="${esc(a.id)}" data-tone="${toneOf(a)}">
            <div class="app-card-head">${tile(a.icon || "spark", toneOf(a))}
              <div><div class="app-name">${esc(a.name)}</div><div class="app-meta">
                ${st.waiting ? `<span class="badge waiting">${st.waiting} 待处理</span>` : ""}
                ${st.busy ? `<span class="badge running">${st.busy} 进行中</span>` : ""}
                ${!st.waiting && !st.busy ? `<span class="muted small">空闲</span>` : ""}</div></div></div>
            <p class="app-desc">${esc(a.description || "")}</p>
            <div class="app-flows">${a.workflows.map(w => `<span class="app-flow">${esc(w.label)}</span>`).join("")}
              ${(a.pages || []).map(pg => `<span class="app-flow">${esc(pg.label)}</span>`).join("")}</div></div>`;
        }).join("")}
          <div class="app-card soon"><div class="app-card-head">${tile("plus", "slate")}
            <div><div class="app-name">更多应用</div><div class="app-meta"><span class="muted small">接入中</span></div></div></div>
            <p class="app-desc">新的业务工作流接入平台后会出现在这里，共用同一套任务、审核和文件。</p></div>
        </div></section>
      <a class="platform-line" href="#/status"><span class="${failing ? "bad-dot" : "ok-dot"}"></span>
        <span>${alive} 个执行进程在线 · ${failing ? `${failing} 项需要注意` : "各项检查正常"}</span>
        <span class="spacer"></span><span>运行状态</span>${icon("arrow")}</a>
    </div>`;
    $app.querySelectorAll(".app-card[data-app]").forEach(c => c.onclick = () => { location.hash = "#/app/" + c.dataset.app; });
  }
  await draw();
  timer = setInterval(draw, 8000);
}

// ---- 带货视频剪辑: the app's own home, made for the business team ------------------------------------
// One big button to start, what waits for you, and your recent videos. Nothing else on the first screen.

// The list API sends each task's title ("温润素言 · 切片"), not its input; the task page has both.
function clipName(t) {
  const i = t.input || {};
  if (t.workflow_type !== "clip") return title(t);
  return i.product_id || i.product?.name || String(t.title || "").split(" · ")[0] || "未命名";
}
function clipKind(t) {
  if (t.workflow_type === "ingest") return "素材入库";
  const mode = t.input?.mode || (String(t.title || "").includes("素材带货") ? "material" : "slice");
  return mode === "material" ? "商品实拍" : "直播回放";
}
// Where a video stands, said the way a person would (and the class that colours it).
function clipState(t) {
  const key = (t.current_step || "").replace("waiting: ", "");
  if (t.status === "waiting") return [{ confirm_plan: "等你确认方案", review_video: "等你审核成片", needs_input: "需要你补充时段",
    confirm_segments: "等你确认素材片段" }[key] || "等你处理", "you"];
  if (t.status === "pending" || t.status === "running") return ["剪辑中…", "work"];
  if (t.status === "succeeded") return t.outcome === "delivered" ? ["已完成", "done"] : ["没有交付", "off"];
  if (t.status === "failed") return ["出错了", "bad"];
  return ["已取消", "off"];
}
function simpleRow(t) {
  const [state, cls] = clipState(t);
  const video = t.status === "succeeded" && t.outcome === "delivered";
  const act = cls === "you" ? `<span class="row-btn you">去处理</span>` : video ? `<span class="row-btn">查看</span>` : "";
  return `<a class="simple-row" href="#/task/${esc(t.id)}">
    <span class="state-dot ${cls}"></span>
    <div class="main"><div class="t">${esc(clipName(t))}</div><div class="s">${esc(clipKind(t))} · ${when(t.created_at).slice(0, 11)}</div></div>
    <span class="state ${cls}">${esc(state)}</span>${act}</a>`;
}

async function videoHome(app) {
  const tone = toneOf(app);
  async function draw() {
    let rows = [];
    try { rows = await api("GET", "/tasks?limit=60&workflow_type=clip,ingest"); } catch { /* shown as nothing yet */ }
    const waiting = rows.filter(r => r.status === "waiting");
    const recent = rows.filter(r => r.workflow_type === "clip" && r.status !== "waiting").slice(0, 8);
    $app.innerHTML = `<div class="simple-page">
      <div class="simple-head">${tile(app.icon || "video", tone, "lg")}
        <div><h1>${esc(app.name)}</h1><p>从直播回放或商品实拍，自动剪出带货短视频。</p></div></div>
      <a class="big-start" href="#/new/clip" data-tone="${tone}">
        <span class="big-start-icon">${icon("plus")}</span>
        <div><b>剪一条新视频</b><span>填款名，选从哪里剪，剩下的交给系统</span></div>${icon("arrow")}</a>
      ${waiting.length ? `<section><h2 class="simple-title">等你处理 <span class="count-pill">${waiting.length}</span></h2>
        <div class="simple-list">${waiting.map(simpleRow).join("")}</div></section>` : ""}
      <section><h2 class="simple-title">最近的视频${recent.length ? `<a class="link" href="#/app/video/all">全部</a>` : ""}</h2>
        ${recent.length ? `<div class="simple-list">${recent.map(simpleRow).join("")}</div>`
          : `<div class="empty">${icon("video")}还没有视频。点上面的“剪一条新视频”开始。</div>`}</section>
      <div class="minor-links">${icon("library")}素材：<a href="#/library">素材库</a><span>·</span><a href="#/new/ingest">登记新素材</a></div>
    </div>`;
  }
  await draw();
  timer = setInterval(draw, 5000);
}

// How an app is used, in three steps, shown on its page (the video app's follows spec 3.1: a person
// acts only at submit, plan confirmation and video review).
const HOW = {
  video: [["提交任务", "选模式，填款名，选一场回放或写好脚本"], ["确认方案", "看系统挑的原话和分镜，可以改；也可以关掉这一步"],
    ["审核成片", "在手机尺寸里预览，逐镜修改，通过后下载"]],
  docs: [["写下主题和要点", "事实、数字、结论，每行一条"], ["审核草稿", "批准、直接修改，或写意见让它重写"], ["下载文档", "Markdown 文件"]],
};

// An app's own page: how it works, start its work, open its pages, and its tasks.
async function appPage(id) {
  if (id === "video" && APPS.some(a => a.id === "video")) return videoHome(APPS.find(a => a.id === "video"));
  const full = id.endsWith("/all");  // an app's complete task list, with filters
  if (full) id = id.slice(0, -4);
  const app = APPS.find(a => a.id === id);
  if (!app) { $app.innerHTML = `<div class="page-pad"><div class="box bad">没有这个应用：${esc(id)}</div></div>`; return; }
  const types = app.workflows.map(w => w.type), tone = toneOf(app);
  const how = HOW[app.id] ? `<div class="how" data-tone="${tone}">${HOW[app.id].map(([b, s], i) =>
    `<div class="how-step"><span class="how-num">${i + 1}</span><div><b>${esc(b)}</b><span>${esc(s)}</span></div></div>`).join("")}</div>` : "";
  const quick = `${how}<div class="quick-grid">
    ${app.workflows.map(w => `<a class="quick-card" href="#/new/${esc(w.type)}">${tile(w.type === "ingest" ? "upload" : FLOW_ICON[w.type] || "spark", tone)}
      <div><div class="quick-title">${w.type === "clip" ? "新建剪辑" : "新建：" + esc(w.label)}</div><div class="small muted">${esc(FLOW_TIP[w.type] || "")}</div></div></a>`).join("")}
    ${(app.pages || []).map(pg => `<a class="quick-card" href="#/${esc(pg.route)}">${tile(pg.icon || "file", tone)}
      <div><div class="quick-title">${esc(pg.label)}</div><div class="small muted">${esc(pg.description || "")}</div></div></a>`).join("")}
  </div><h2 class="section-title">${icon("list")}任务</h2>`;
  if (full) {  // everything, with the status tabs: for whoever needs to dig
    return taskPage({ heading: "全部任务", subtitle: "", types,
      crumbs: `<a href="#/">首页</a><span class="sep">/</span><a href="#/app/${esc(app.id)}">${esc(app.name)}</a><span class="sep">/</span><span>全部任务</span>` });
  }
  return taskPage({ heading: `${tile(app.icon || "spark", tone)}<span>${esc(app.name)}</span>`, subtitle: esc(app.description || ""),
    actions: `<a href="#/new/${esc(types[0])}"><button class="accent">${icon("plus")}新建</button></a>`,
    types, before: quick });
}

// ---- new task -----------------------------------------------------------------------------------

function lines(text) { return text.split("\n").map(s => s.trim()).filter(Boolean); }
function words(text) { return text.split(/[,，、\s]+/).map(s => s.trim()).filter(Boolean); }

// A form drawn from a workflow's input schema (its pydantic model), so a new workflow needs no page
// code: text, numbers, yes/no, a choice from a list, and lists of text (one per line). A field of any
// other kind means no form; the JSON box below is used instead.
// Send a file in chunks; after a dropped connection or a 409, carry on from where the server got to.
let uploading = 0;  // files still on their way: the form waits for them
async function uploadFile(file, progress) {
  const up = await api("POST", "/uploads", { name: file.name, bytes: file.size, mime: file.type || null,
    created_by: me() });
  let offset = up.received, failures = 0;
  while (offset < file.size) {
    try {
      const r = await fetch(`/api/v1/uploads/${up.id}?offset=${offset}`,
        { method: "PUT", body: file.slice(offset, offset + up.chunk_bytes) });
      const data = await r.json();
      if (r.status === 409) offset = data.detail.received;
      else if (!r.ok) throw new Error(problem({ status: r.status, detail: data.detail }));
      else { offset = data.received; failures = 0; }
    } catch (e) {
      if (++failures > 5) throw e;
      await new Promise(res => setTimeout(res, 1500 * failures));
      offset = (await api("GET", "/uploads/" + up.id)).received;  // resume where the server got to
    }
    progress(offset / Math.max(1, file.size));
  }
  return up.id;
}

function schemaField(name, f, required) {
  if (f.anyOf && f.anyOf.length === 2 && f.anyOf.some(a => a.type === "null")) {  // Optional[...]: draw the inner type
    const inner = f.anyOf.find(a => a.type !== "null");
    f = { ...inner, title: f.title, description: f.description, default: f.default };
  }
  const label = esc(f.title || name) + (f.description ? ` <span class="muted small">（${esc(f.description)}）</span>` : "");
  const def = f.default, n = esc(name);
  if (f["x-upload"])
    return `<label class="field"><span>${label}</span><input type="file" data-upload-for="${n}">
      <input type="hidden" name="${n}" data-kind="upload"><span class="small muted" data-progress="${n}"></span></label>`;
  if (f.enum) {
    return `<label class="field"><span>${label}</span><select name="${n}" data-kind="enum">
      ${f.enum.map(o => `<option ${o === def ? "selected" : ""}>${esc(o)}</option>`).join("")}</select></label>`;
  }
  if (f.type === "boolean")
    return `<label class="field"><input type="checkbox" name="${n}" data-kind="bool" ${def ? "checked" : ""}> ${label}</label>`;
  if (f.type === "integer" || f.type === "number")
    return `<label class="field"><span>${label}</span><input type="number" name="${n}" data-kind="${f.type}"
      ${f.type === "number" ? 'step="any"' : ""} value="${def ?? ""}" style="width:120px"></label>`;
  if (f.type === "array" && f.items?.type === "string")
    return `<label class="field"><span>${label}（每行一个）</span><textarea name="${n}" data-kind="lines" rows="3">${esc((def || []).join("\n"))}</textarea></label>`;
  if (f.type === "string") {
    const req = required ? "required" : "";
    return !f.maxLength || f.maxLength > 300
      ? `<label class="field"><span>${label}</span><textarea name="${n}" data-kind="text" rows="5" ${req}>${esc(def ?? "")}</textarea></label>`
      : `<label class="field"><span>${label}</span><input name="${n}" data-kind="text" value="${esc(def ?? "")}" ${req}></label>`;
  }
  return null;
}

function schemaForm(schema) {
  const req = new Set(schema.required || []);
  const parts = Object.entries(schema.properties || {}).map(([k, f]) => schemaField(k, f, req.has(k)));
  return parts.includes(null) || !parts.length ? null : parts.join("");
}

function schemaInput(f, schema) {
  const out = {}, req = schema.required || [];
  for (const name of Object.keys(schema.properties || {})) {
    const el = f.elements.namedItem(name);  // not f.elements[name]: a field may be called "length"
    if (!el) continue;
    const kind = el.dataset.kind;
    if (kind === "upload") { if (el.value) out[name] = el.value; }
    else if (kind === "bool") out[name] = el.checked;
    else if (kind === "integer" || kind === "number") { if (el.value !== "") out[name] = +el.value; }
    else if (kind === "lines") out[name] = el.value.split("\n").map(x => x.trim()).filter(Boolean);
    else if (el.value !== "" || req.includes(name)) out[name] = el.value;
  }
  return out;
}

const FLOW_TIP = {
  clip: "剪一条带货短视频：出片前请你确认分镜，出片后请你审核成片。",
  ingest: "把直播回放或商品实拍登记进素材库；回放里找到的讲解段会请你确认。",
  report: "模型按要点起草一份文档，你可以批准、直接修改，或写意见让它重写。",
  echo: "平台自测用的小任务。",
};
const FLOW_ORDER = ["clip", "ingest", "report", "echo"];

// The tools people start work with, by what they are called on the page.
const TOOL_NAME = { clip: "剪一条新视频", ingest: "登记新素材", report: "起草一份文档", echo: "平台自测" };
const TOOL_ICON = { clip: "scissors", ingest: "upload", report: "doc", echo: "spark" };
function toolName(type) { return TOOL_NAME[type] || WORKFLOW[type] || type; }

// The tools, grouped by the app they belong to (workflows no app claims go under 其他).
function toolGroups(flows) {
  const groups = APPS.filter(a => !a.hidden).map(a => ({ app: a, flows: flows.filter(w => a.workflows.some(x => x.type === w.type)) }))
    .filter(g => g.flows.length);
  const claimed = new Set(groups.flatMap(g => g.flows.map(w => w.type)));
  const rest = flows.filter(w => !claimed.has(w.type));
  if (rest.length) groups.push({ app: { id: "", name: "其他", icon: "spark" }, flows: rest });
  return groups;
}

// 首页 / 新建任务 / <this tool ▾>: the last part is a menu to switch to any other tool.
function toolCrumbs(flows, current) {
  const menu = toolGroups(flows).map(g => `<div class="menu-group">${esc(g.app.name)}</div>`
    + g.flows.map(w => `<a class="menu-item ${w.type === current ? "on" : ""}" href="#/new/${esc(w.type)}">
        ${tile(TOOL_ICON[w.type] || FLOW_ICON[w.type] || "spark", flowTone(w.type), "sm")}<span>${esc(toolName(w.type))}</span>
        ${w.type === current ? icon("check") : ""}</a>`).join("")).join("");
  return `<nav class="crumbs crumbs-strong" aria-label="位置"><a href="#/">首页</a><span class="sep">/</span>
    <a href="#/new">新建任务</a><span class="sep">/</span>
    <details class="crumb-menu"><summary>${esc(toolName(current))}${icon("chev")}</summary>
      <div class="menu" role="menu"><div class="menu-head">换一个工具</div>${menu}</div></details></nav>`;
}

// The new-task page. Without a tool: the list of tools, grouped by app. With one: its form, under a
// breadcrumb that leads back to the list or straight to another tool.
async function newTask(pre = null) {
  let flows;
  try { flows = await api("GET", "/workflows"); }
  catch (e) { $app.innerHTML = `<div class="page-pad"><div class="box bad">${esc(problem(e))}</div></div>`; return; }
  const hiddenTools = APPS.filter(a => a.hidden).flatMap(a => a.workflows.map(w => w.type));
  flows = flows.filter(w => !hiddenTools.includes(w.type) || w.type === pre);  // platform tools only when asked for
  flows.sort((a, b) => ((FLOW_ORDER.indexOf(a.type) + 1) || 99) - ((FLOW_ORDER.indexOf(b.type) + 1) || 99));
  const current = flows.find(w => w.type === pre);

  if (!current) {  // 新建任务: every tool, grouped by app
    $app.innerHTML = `<div class="form-page">
      <nav class="crumbs crumbs-strong" aria-label="位置"><a href="#/">首页</a><span class="sep">/</span><span>新建任务</span></nav>
      <h1>新建任务</h1><p class="muted" style="margin:6px 0 24px">选一个工具开始。</p>
      ${toolGroups(flows).map(g => `<section class="tool-group"><h2 class="simple-title">${esc(g.app.name)}</h2>
        <div class="tool-grid">${g.flows.map(w => `<a class="tool-card" href="#/new/${esc(w.type)}">
          ${tile(TOOL_ICON[w.type] || FLOW_ICON[w.type] || "spark", flowTone(w.type))}
          <div><b>${esc(toolName(w.type))}</b><span>${esc(FLOW_TIP[w.type] || "")}</span></div>${icon("arrow")}</a>`).join("")}</div>
      </section>`).join("")}</div>`;
    return;
  }
  const type = current.type;
  $app.innerHTML = `<div class="form-page">${toolCrumbs(flows, type)}
    <h1>${esc(toolName(type))}</h1>
    <p class="muted" style="margin:6px 0 20px">${type === "clip" ? "回答三个问题就行，剩下的交给系统。" : esc(FLOW_TIP[type] || "")}</p>
    <div id="flow-body"></div></div>`;
  if (type === "clip") clipForm(document.getElementById("flow-body"));
  else genericForm(document.getElementById("flow-body"), current);
}
async function submitTask(type, input, button) {
  if (button) button.disabled = true;
  try {
    const r = await api("POST", "/tasks", { workflow_type: type, input, created_by: me(), client_request_id: submitTask.request });
    submitTask.request = uid();
    location.hash = "#/task/" + r.task_id;
    refreshSessions();
  } catch (e) { toast("提交失败：" + problem(e), true); }
  finally { if (button) button.disabled = false; }
}
submitTask.request = uid();  // the same submit twice (a double click) creates one task

// 剪一条新视频: as few questions as possible. Only the product is required; the system picks the replay
// (or writes the voice-over) when nobody says otherwise. The rest is under 更多选项.
const LENGTHS = [["short", "短", "15–25 秒", [15000, 25000]], ["mid", "中", "30–45 秒", [30000, 45000]],
  ["long", "长", "50–60 秒", [50000, 60000]]];

async function clipForm(box) {
  let products = [];
  try { products = await api("GET", "/library/products"); } catch { /* the library is optional: type the name */ }
  box.innerHTML = `<form id="cf" class="simple-form" autocomplete="off">
    <div class="q"><label class="q-label" for="product">卖哪一款？</label>
      <input id="product" name="product_id" list="product-list" required placeholder="输入款名，如 温润素言">
      <datalist id="product-list">${products.map(p => `<option value="${esc(p.product)}">`).join("")}</datalist>
      <div class="q-hint" id="product-info"></div></div>

    <div class="q"><div class="q-label">从哪里剪？</div>
      <div class="choice-row">
        <label class="choice"><input type="radio" name="mode" value="slice" checked><b>直播回放</b><span>剪主播讲这款的原话</span></label>
        <label class="choice"><input type="radio" name="mode" value="material"><b>商品实拍</b><span>配上口播稿和 AI 配音</span></label>
      </div>
      <div data-mode="slice" class="q-sub"><span id="replay-chosen">系统自动找讲这款的回放</span>
        <button type="button" class="link-btn" id="pick-replay">换一场</button>
        <div class="picker" id="replays" hidden></div></div>
      <div data-mode="material" class="q-sub" hidden>
        <textarea name="script" rows="4" placeholder="口播稿（可以不填，系统按商品资料写一版）"></textarea>
        <label class="inline-check" data-final hidden><input type="checkbox" name="final"> 这是定稿，一个字都不要改</label></div></div>

    <div class="q"><div class="q-label">剪多长？</div>
      <div class="choice-row three">${LENGTHS.map(([v, n, d], i) => `<label class="choice small"><input type="radio" name="len" value="${v}" ${i === 1 ? "checked" : ""}>
        <b>${n}</b><span>${d}</span></label>`).join("")}</div></div>

    <details class="more"><summary>${icon("chev")}更多选项</summary><div class="more-body">
      <label class="switch field"><input type="checkbox" name="confirm_plan" checked><span class="switch-text">
        <b>出片前先给我看方案</b><span>关掉则直接出片，只在最后审核成片。</span></span></label>
      <label class="switch field"><input type="checkbox" name="closeups" checked><span class="switch-text">
        <b>加商品特写</b><span>讲面料、颜色、版型的句子配上商品特写，主播的声音不变；开头先是主播本人。</span></span></label>
      <div class="grid2">
        <label class="field"><span>主推卖点</span><input name="focus" placeholder="如 显瘦，不贴腿"></label>
        <label class="field"><span>开头要说到的词</span><input name="hook_keywords" placeholder="如 微喇"></label>
        <label class="field"><span>只在回放这一段里找：从</span><input name="start" placeholder="如 1:02:00"></label>
        <label class="field"><span>到</span><input name="end" placeholder="如 1:15:00"></label>
      </div>
      <label class="field"><input type="checkbox" name="allow_substitute"> 缺画面时可以用相近的素材</label>
    </div></details>

    <div class="submit-row"><button class="accent big" type="submit">${icon("scissors")}开始剪辑</button>
      <span class="muted small" id="clip-tip"></span></div>
  </form>`;
  const f = box.querySelector("#cf");
  const mode = () => f.querySelector("input[name=mode]:checked").value;
  const sync = () => {
    box.querySelectorAll("[data-mode]").forEach(d => { d.hidden = d.dataset.mode !== mode(); });
    box.querySelector("[data-final]").hidden = !f.script.value.trim();
    box.querySelector("#clip-tip").textContent = f.confirm_plan.checked
      ? "大约 3–5 分钟后，方案会出现在“等你处理”里。" : "提交后直接出片，好了会请你审核。";
  };
  f.addEventListener("change", sync);
  f.script.addEventListener("input", sync);

  let asked = null, replay = "";
  async function info() {
    const product = f.product_id.value.trim(), p = products.find(x => x.product === product);
    box.querySelector("#product-info").textContent = !product ? "" : p
      ? `素材库里有：直播讲解 ${p.sell_blocks} 段 · 实拍镜头 ${p.shots} 段` : "素材库里还没有这一款，也可以提交，系统会去回放里找。";
  }
  async function loadReplays() {
    const product = f.product_id.value.trim(), list = box.querySelector("#replays");
    if (product === asked) return;
    asked = product;
    let rows;
    try { rows = await api("GET", "/library/assets?kind=replay" + (product ? "&product=" + encodeURIComponent(product) : "")); }
    catch {
      list.innerHTML = `<input name="replay_path" placeholder="回放文件路径，如 material/回放.mp4">`;
      return;
    }
    if (asked !== product) return;
    list.innerHTML = `<label class="pick"><input type="radio" name="replay" value="" ${replay ? "" : "checked"}>
        <div class="main"><div class="t">自动找（推荐）</div></div></label>`
      + rows.map(r => `<label class="pick"><input type="radio" name="replay" value="${esc(r.path)}" ${r.path === replay ? "checked" : ""}>
        <div class="main"><div class="t">${esc(r.name)}</div><div class="s">${r.duration_ms ? clock(r.duration_ms) : ""}${r.status === "pending"
          ? " · 还没确认入库" : product ? (r.segments ? ` · 讲到这款 ${r.segments} 段` : " · 没讲这款") : ""}</div></div></label>`).join("")
      + (rows.length ? "" : `<div class="muted small">素材库里还没有回放。</div>`);
  }
  box.querySelector("#pick-replay").onclick = () => {
    const list = box.querySelector("#replays");
    list.hidden = !list.hidden;
    if (!list.hidden) loadReplays();
  };
  box.querySelector("#replays").addEventListener("change", e => {
    if (e.target.name !== "replay") return;
    replay = e.target.value;
    box.querySelector("#replay-chosen").textContent = replay ? "用这场：" + fileName(replay) : "系统自动找讲这款的回放";
  });
  let t;
  f.product_id.addEventListener("input", () => {
    clearTimeout(t);
    t = setTimeout(() => { info(); if (!box.querySelector("#replays").hidden) loadReplays(); }, 250);
  });
  sync();
  f.product_id.focus();

  f.onsubmit = ev => {
    ev.preventDefault();
    const len = LENGTHS.find(x => x[0] === f.querySelector("input[name=len]:checked").value);
    const input = { mode: mode(), product_id: f.product_id.value.trim(), options: {
      target_ms: len[3], confirm_plan: f.confirm_plan.checked, focus: words(f.focus.value),
      hook_keywords: words(f.hook_keywords.value), allow_substitute: f.allow_substitute.checked,
      closeups: f.closeups.checked } };
    if (!input.product_id) return toast("请填写款名", true);
    if (input.mode === "slice") {
      const path = replay || f.elements.namedItem("replay_path")?.value.trim() || "";
      const range = {};
      if (f.start.value.trim()) range.start_ms = f.start.value.trim();
      if (f.end.value.trim()) range.end_ms = f.end.value.trim();
      if ((range.start_ms || range.end_ms) && !path) return toast("要指定时段，请先在“换一场”里选一场回放", true);
      input.source_videos = path ? [{ asset_id: path, ...range }] : [];
    } else if (f.script.value.trim()) {
      input.script = { text: f.script.value.trim(), status: f.final.checked ? "final" : "draft" };
    }
    submitTask("clip", input, f.querySelector("button[type=submit]"));
  };
}

// Any other workflow: a form drawn from its input schema (echo has a hand-made one), and a JSON box.
function genericForm(box, wf) {
  const isEcho = wf.type === "echo";
  const form = isEcho ? `
      <label class="field"><span>文字</span><input name="text" value="测试"></label>
      <label class="field half"><span>步骤数</span><input name="steps" type="number" value="3"></label>
      <label class="field half"><span>每步秒数</span><input name="step_s" type="number" value="1"></label>
      <label class="field"><input type="checkbox" name="review" checked> 交付前要人审核</label>`
    : schemaForm(wf.input_schema);
  box.innerHTML = `<form id="f" autocomplete="off"><div class="form-card"><div class="fields" id="fields">
      ${form ?? `<p class="muted">这个类型的输入表单画不出来，请在下面的 JSON 里填写。</p>`}</div>
      <details class="json-panel more" ${form ? "" : "open"}><summary>${icon("chev")}高级：直接编辑提交的 JSON</summary>
        <div class="more-body"><p class="small muted">修改这里会覆盖上面的表单。</p><textarea name="json" rows="8"></textarea></div></details></div>
    <div class="submit-bar"><span class="tip">${esc(FLOW_TIP[wf.type] || "")}</span><span class="spacer"></span>
      <button class="accent big" type="submit">${icon("up")}提交</button></div></form>`;
  const f = box.querySelector("#f");
  let jsonEdited = false;
  const current = () => isEcho ? { text: f.text.value, steps: +f.steps.value, step_s: +f.step_s.value, review: f.review.checked }
    : schemaInput(f, wf.input_schema);
  const sync = () => { if (!jsonEdited) f.json.value = JSON.stringify(current(), null, 1); };
  f.json.oninput = () => { jsonEdited = true; };
  box.querySelectorAll("#fields input, #fields select, #fields textarea").forEach(el => { el.addEventListener("input", sync); el.addEventListener("change", sync); });
  sync();
  f.addEventListener("change", async ev => {  // a file picked for an upload field: send it now
    const pick = ev.target;
    if (!pick.dataset?.uploadFor || !pick.files.length) return;
    const name = pick.dataset.uploadFor, hidden = f.elements.namedItem(name);
    const show = f.querySelector(`[data-progress="${name}"]`), file = pick.files[0];
    const mb = (file.size / 1048576).toFixed(1);
    hidden.value = "";
    uploading++;
    try {
      const id = await uploadFile(file, x => { show.textContent = `上传中 ${Math.floor(x * 100)}%（${mb} MB）`; });
      hidden.value = id;
      show.textContent = `已上传（${mb} MB）`;
      sync();
    } catch (e) {
      show.textContent = "上传失败：" + (e.message || problem(e));
    } finally { uploading--; }
  });
  f.onsubmit = ev => {
    ev.preventDefault();
    if (uploading) return toast("文件还在上传，传完再提交", true);
    let input;
    try { input = jsonEdited ? JSON.parse(f.json.value) : current(); }
    catch { return toast("JSON 格式不对", true); }
    submitTask(wf.type, input, f.querySelector("button[type=submit]"));
  };
}

// ---- a task, shown as a conversation with the agent ------------------------------------------------

function fileName(p) { return String(p || "").split(/[\\/]/).pop(); }

// What was asked, in a sentence, with the files and options as chips (the person's message).
function request(t) {
  const i = t.input || {}, chips = [];
  let text;
  if (t.workflow_type === "clip") {
    const [lo, hi] = i.options?.target_ms || [];
    text = `剪一条「${i.product_id}」的带货视频（${i.mode === "material" ? "素材带货" : "直播切片"}${lo ? `，${lo / 1000}–${hi / 1000} 秒` : ""}）`;
    (i.source_videos || []).forEach(v => chips.push(["video", fileName(v.asset_id) + (v.start_ms ? ` ${v.start_ms}–${v.end_ms || ""}` : "")]));
    (i.product_shots || []).forEach(s => chips.push(["file", fileName(s)]));
    if (i.options?.focus?.length) chips.push(["spark", "卖点：" + i.options.focus.join("、")]);
    if (i.options?.hook_keywords?.length) chips.push(["spark", "开头：" + i.options.hook_keywords.join("、")]);
    if (i.options && !i.options.confirm_plan) chips.push(["check", "不用确认分镜"]);
    if (i.options?.closeups) chips.push(["spark", "加商品特写"]);
    if (i.script?.text) text += `\n口播脚本（${i.script.status === "final" ? "定稿" : "草稿"}）：${i.script.text.slice(0, 120)}`;
  } else if (t.workflow_type === "ingest") {
    text = `把这个${i.kind === "footage" ? "商品实拍素材" : "直播回放"}登记进素材库`
      + (i.products?.length ? `，${i.kind === "footage" ? "拍的是" : "找这些款"}：${i.products.join("、")}${i.color ? `（${i.color}）` : ""}` : "，在所有商品里找");
    chips.push(["video", i.path ? fileName(i.path) : "上传的文件"]);
    if (!i.confirm) chips.push(["check", "不用人工确认"]);
  } else if (t.workflow_type === "report") {
    text = `起草一份文档：「${i.topic}」` + (i.notes ? `\n要点：${i.notes.slice(0, 300)}` : "");
    if (i.audience) chips.push(["doc", "读者：" + i.audience]);
    if (i.length) chips.push(["doc", { short: "约 300 字", medium: "约 800 字", long: "约 1500 字" }[i.length] || i.length]);
  } else if (t.workflow_type === "echo") {
    text = `测试任务：${i.text}`;
    if (i.review) chips.push(["check", "交付前要人审核"]);
  } else {
    text = JSON.stringify(i).slice(0, 300);
  }
  return `<div class="msg-human"><div class="meta">${esc(t.created_by || "未署名")} · ${when(t.created_at)}</div>
    <div class="bubble">${esc(text)}</div>
    ${chips.length ? `<div class="chips">${chips.map(([ic, c]) => `<span class="chip">${icon(ic)}<span>${esc(c)}</span></span>`).join("")}</div>` : ""}</div>`;
}

// The person's answer to a question, said as a sentence.
function answerText(w) {
  const b = w.decision_body || {};
  if (b.action === "cancel") return "这场没讲这个商品，取消";
  if (b.start !== undefined) return `在 ${b.start}–${b.end} 之间找`;
  let s = VERDICT[b.verdict] || b.verdict || "回答";
  if (b.verdict === "edit") {
    if (b.edits) s = `修改了 ${b.edits.length} 处，再看一次`;
    else if (b.segments) s = `改了片段（${b.segments.length} 段），再看一次`;
    else if (b.text !== undefined) s = "按我改的文字再审一次";
  }
  if (b.verdict === "approve" && w.key === "confirm_segments") s = "确认入库";
  return s + (b.reason ? `\n${b.reason}` : "");
}

function errorHint(kind, error, full) {
  const first = String(error || "").split("\n")[0];
  const gateway = /Timeout|timed out|Connection|RateLimit|InternalServerError/.test(error || "");
  return `<div class="error-hint"><b>${esc(ERROR_KIND[kind] || kind || "出错")}</b>：${esc(first)}
    ${gateway ? `<div class="hint">模型服务暂时不可用或太慢。做完的步骤都保存着，稍后点“重试”会从出错的步骤继续。</div>` : ""}
    ${full ? `<details><summary class="small">技术细节</summary><pre>${esc(full)}</pre></details>` : ""}</div>`;
}

const expandedGroups = new Set();  // process groups the person opened (kept across refreshes)

function timeline(t, events, history) {
  const segs = [];  // {who: "human"|"ai"|"line", html}
  const ai = html => { const last = segs.at(-1); if (last?.who === "ai") last.parts.push(html); else segs.push({ who: "ai", parts: [html] }); };
  let group = [], groupNo = 0;
  const live = ["running", "pending"].includes(t.status);
  const flush = (isLast = false) => {
    if (!group.length && !(isLast && live)) return;
    const n = groupNo++, open = expandedGroups.has(n) || (isLast && live);
    const rows = group.map(g => `<div class="step-row">${icon("check")}<span>${esc(g.name)}</span><span class="when">${esc(g.at)}</span></div>`).join("");
    const liveRow = isLast && live ? `<div class="step-row live shimmer">${icon("loader")}<span>${t.status === "pending"
      ? "排队中，等待执行进程领取" : "正在进行下一步…"}</span></div>` : "";
    const label = isLast && live ? `正在执行 · 已完成 ${group.length} 步` : `执行了 ${group.length} 个步骤`;
    ai(`<div class="process ${open ? "" : "collapsed"}" data-group="${n}">
      <button type="button" class="process-summary">${icon("chev", "chev")}<span>${label}</span></button>
      <div class="steps">${rows}${liveRow}</div></div>`);
    group = [];
  };
  for (const e of events) {
    const d = e.data || {};
    if (e.kind === "step") {
      if (!String(d.step).startsWith("waiting: ")) group.push({ name: step(d.step), at: when(e.at).slice(-8) });
    } else if (e.kind === "waiting") {
      flush();
      const w = history.find(x => x.id === d.waitpoint);
      ai(`<div class="ai-text">需要你来确认：<b>${esc(KEY[d.key] || d.key)}</b>${d.version ? `（v${d.version}）` : ""}</div>`);
      if (w && w.decision_body) {
        segs.push({ who: "human", html: `<div class="msg-human"><div class="meta">${esc(w.decided_by || "未署名")} · ${when(w.decided_at)}</div>
          <div class="bubble">${esc(answerText(w))}</div></div>` });
      } else if (w && w.status === "cancelled") {
        segs.push({ who: "line", html: `<div class="system-line">问题已关闭：${esc(w.close_reason || "任务取消")}</div>` });
      }
    } else if (e.kind === "decision_not_accepted") {
      ai(`<div class="box warn">上一个回答没有被接受：${esc(d.reason)}</div>`);
    } else if (e.kind === "failed" || e.kind === "worker_lost") {
      flush();
      const latest = !events.slice(events.indexOf(e) + 1).some(x => ["failed", "worker_lost", "succeeded"].includes(x.kind));
      ai(errorHint(d.kind || "worker_lost", d.error || "执行进程没有在租约到期前报到", latest && t.status === "failed" ? t.error : ""));
    } else if (e.kind === "retry") {
      segs.push({ who: "line", html: `<div class="system-line">${esc(d.by || "有人")} 点了重试 · ${when(e.at)}：从出错的步骤继续</div>` });
    } else if (e.kind === "cancelled" || e.kind === "cancel_requested") {
      flush();
      segs.push({ who: "line", html: `<div class="system-line">${e.kind === "cancelled" ? "任务已取消" : `${esc(d.by || "有人")} 请求取消`} · ${when(e.at)}</div>` });
    } else if (e.kind === "succeeded") {
      flush();
      ai(`<div class="ai-text">${t.outcome === "delivered" ? icon("check") + " " : ""}<b>${esc(OUTCOME[t.outcome] || t.outcome)}</b></div>
        ${summary(t.summary)}${t.artifacts.length ? artifactsCard(t.artifacts) : ""}`);
    } else if (e.kind.startsWith("workflow.")) {  // a workflow's own note: in words where we know it
      const said = { product_skipped: `跳过「${d.product}」：${d.reason || ""}`,
        command_already_applied: "上一次的回答已经生效，接着往下做" }[e.kind.slice(9)];
      ai(`<div class="small muted">${esc(said || `${e.kind.slice(9)}：${JSON.stringify(d)}`)}</div>`);
    }
  }
  flush(true);
  const name = esc(WORKFLOW[t.workflow_type] || t.workflow_type);
  return request(t) + segs.map(s => s.who === "human" || s.who === "line" ? s.html
    : `<div class="msg-ai"><div class="ai-avatar">${icon(FLOW_ICON[t.workflow_type] || "spark")}</div>
        <div class="ai-body"><div class="ai-name">${name}</div>${s.parts.join("")}</div></div>`).join("");
}

function artifactsCard(list) {
  return `<div class="artifacts"><div class="artifacts-head">${icon("file")}交付文件 · ${list.length} 个</div>
    <div class="artifacts-body">${files(list)}</div></div>`;
}

function statusBar(t) {
  const can = ["pending", "running", "waiting"].includes(t.status);
  const cancel = can ? `<button class="ghost small" id="cancel">${icon("stop")}取消任务</button>` : "";
  if (t.status === "pending") return `${icon("loader", "spin")}<span>排队中，等待执行进程领取</span><span class="spacer"></span>${cancel}`;
  if (t.status === "running") {
    const pct = t.progress != null ? ` · ${Math.round(t.progress * 100)}%` : "";
    return `${icon("loader", "spin")}<span class="shimmer">${t.current_step ? `刚完成：${esc(step(t.current_step))}，正在进行下一步` : "开始执行"}${pct}</span>
      ${t.cancel_requested ? `<span class="badge waiting">已请求取消</span>` : ""}<span class="spacer"></span>${cancel}`;
  }
  if (t.status === "waiting") return `${icon("hand")}<span>等你确认：<b>${esc(KEY[t.waiting_for?.key] || t.waiting_for?.key)}</b></span>
    <span class="spacer"></span><button class="small" id="goto">去处理</button>${cancel}`;
  if (t.status === "failed") return `${icon("alert")}<span>${esc(ERROR_KIND[t.error_kind] || t.error_kind)}：任务停下了</span>
    <span class="spacer"></span><button class="primary" id="retry">${icon("retry")}重试（从出错的步骤继续）</button>`;
  return `${icon(t.status === "succeeded" ? "check" : "x")}<span>${t.status === "succeeded" ? esc(OUTCOME[t.outcome] || t.outcome) : "已取消"}</span>
    <span class="spacer"></span><a href="#/new"><button class="small">${icon("pen")}新建任务</button></a>`;
}

function taskHead(t, actions = "") {
  const app = appOf(t.workflow_type);
  return `<div class="titles"><div class="crumbs crumbs-strong">${crumbsFor(t.workflow_type)}
      <span>${esc(WORKFLOW[t.workflow_type] || t.workflow_type)}</span></div>
    <div class="title-row">${tile(FLOW_ICON[t.workflow_type] || app?.icon || "spark", flowTone(t.workflow_type))}<h1>${esc(title(t))}</h1>${badge(t.status)}</div>
    <div class="meta">${esc(t.created_by || "未署名")} · 提交于 ${when(t.created_at)}${t.finished_at ? " · 结束于 " + when(t.finished_at) : ""}</div></div>
    <div class="head-actions">${actions}</div>`;
}

async function detail(id) {
  let t;
  try { t = await api("GET", "/tasks/" + id); }
  catch (e) { $app.innerHTML = `<div class="page-pad"><div class="box bad">${esc(problem(e))}</div></div>`; return; }
  if (t.workflow_type === "clip") return clipDetail(id);
  return chatDetail(id);
}

// Any workflow: the task as a conversation with the agent, its questions as approval cards.
async function chatDetail(id) {
  let reviewFor = null;  // the question the review card was drawn for: a refresh never redraws a half-filled answer
  $app.innerHTML = `<div class="task-page"><div class="task-head" id="chat-header"></div>
    <div class="chat"><div class="chat-main"><div id="timeline"></div><div id="review"></div></div>
      <div class="status-line" id="status-bar"></div><div class="hint-bottom" id="hint"></div></div></div>`;
  const scroller = $app.parentElement;
  async function draw(force) {
    let t;
    try { t = await api("GET", "/tasks/" + id); }
    catch (e) { $app.innerHTML = `<div class="page-pad"><div class="box bad">${esc(problem(e))}</div></div>`; clearInterval(timer); return; }
    const [history, events] = await Promise.all([api("GET", `/tasks/${id}/waitpoints`), api("GET", `/tasks/${id}/events`)]);
    const key = [t.status, t.current_step, t.progress, t.waiting_for?.id, events.length, t.artifacts.length].join("|");
    if (key === shown && !force) return;  // nothing new
    const first = !shown;
    shown = key;
    const nearBottom = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 240;
    document.getElementById("chat-header").innerHTML = taskHead(t);
    document.getElementById("timeline").innerHTML = timeline(t, events, history);
    bindTimeline();
    document.getElementById("status-bar").innerHTML = statusBar(t);
    document.getElementById("hint").textContent = `${t.id} · 第 ${t.attempt} 次执行`;
    const review = document.getElementById("review");
    if (t.status === "waiting" && (force || reviewFor !== t.waiting_for.id)) {
      reviewFor = t.waiting_for.id;
      review.innerHTML = `<div class="approval" id="approval"><div class="approval-head"><span class="q-icon">${icon("hand")}</span>
        <span>需要你来确认 · 问题于 ${when(t.waiting_for.opened_at)} 提出</span></div><div class="approval-content" id="review-body"></div></div>`;
      renderReview(document.getElementById("review-body"), t, () => draw(true));
    } else if (t.status !== "waiting") {
      reviewFor = null;
      review.innerHTML = "";
    }
    bindTaskButtons(t, () => draw(true));
    if (first && t.status === "waiting") document.getElementById("approval")?.scrollIntoView({ block: "start" });
    else if (first || nearBottom) scroller.scrollTop = scroller.scrollHeight;
    if (!first) refreshSessions();
  }
  await draw(true);
  timer = setInterval(() => draw(false), 3000);
}

function bindTimeline() {
  document.querySelectorAll(".process-summary").forEach(b => b.onclick = () => {
    const g = b.closest(".process"), n = +g.dataset.group;
    g.classList.toggle("collapsed");
    if (g.classList.contains("collapsed")) expandedGroups.delete(n); else expandedGroups.add(n);
  });
}

function bindTaskButtons(t, redraw) {
  document.querySelectorAll("#cancel").forEach(b => b.onclick = async () => {
    if (!confirm("确定取消这个任务？")) return;
    try { await api("POST", `/tasks/${t.id}/cancel`, { by: me() }); redraw(); refreshSessions(); }
    catch (e) { toast(problem(e), true); }
  });
  document.querySelectorAll("#retry").forEach(b => b.onclick = async () => {
    try { await api("POST", `/tasks/${t.id}/retry`, { by: me() }); redraw(); refreshSessions(); }
    catch (e) { toast(problem(e), true); }
  });
  document.getElementById("goto")?.addEventListener("click", () =>
    document.getElementById("approval")?.scrollIntoView({ behavior: "smooth", block: "start" }));
}

// ---- 剪辑任务: four plain steps; a person acts only at 确认方案 and 审核成片 (spec 3.1) -----------------

// What the system is doing now, said plainly (keyed by the step it just finished).
const DOING = { intake: "在读回放", route_mode: "在读回放", transcribe: "在找主播讲这款的片段", locate_product: "在对齐每一句的时间",
  refine_words: "在看回放画面", look: "在挑主播讲得最好的话", select_quotes: "在排镜头", slice_front: "在排镜头",
  prepare_script: "在排镜头", storyboard: "在配画面", match_assets: "在检查违禁词、价格和材质",
  auto_review: "在整理方案", tts: "在合成视频", build_timeline: "在合成视频", render: "在检查成片", qc: "马上就好",
  deliver: "在交付" };

function clipSteps(t, history) {
  const confirm = t.input?.options?.confirm_plan !== false;
  const names = ["提交", ...(confirm ? ["确认方案"] : []), "审核成片", "完成"];
  const key = t.waiting_for?.key;
  const answered = history.filter(w => w.decision_body).map(w => w.key);
  let at;  // index of the step in progress
  if (t.status === "succeeded") at = names.length;  // all done
  else if (t.status === "waiting") at = key === "review_video" ? names.indexOf("审核成片") : confirm && key === "confirm_plan" ? 1 : 1;
  else at = answered.includes("confirm_plan") || answered.includes("review_video") || !confirm ? names.indexOf("审核成片") : 1;
  const you = t.status === "waiting", stopped = ["failed", "cancelled"].includes(t.status)
    || (t.status === "succeeded" && t.outcome !== "delivered");
  return names.map((name, i) => ({ name, state: i < at ? "done" : i === at ? (stopped ? "bad" : you ? "you" : "now") : "" }));
}

function stepper(steps) {
  return steps.map((s, i) => `${i ? `<span class="st-line ${steps[i - 1].state === "done" ? "done" : ""}"></span>` : ""}
    <span class="st ${s.state}"><span class="n">${s.state === "done" ? icon("check") : s.state === "bad" ? icon("x") : i + 1}</span>${esc(s.name)}</span>`).join("");
}

async function clipDetail(id) {
  let reviewFor = null;
  $app.innerHTML = `<div class="simple-page task-simple"><nav class="crumbs crumbs-strong" aria-label="位置" id="crumbs">
      <a href="#/">首页</a><span class="sep">/</span><a href="#/app/video">带货视频剪辑</a><span class="sep">/</span><span>视频</span></nav>
    <div class="simple-task-head" id="head"></div>
    <div class="stepper simple" id="stepper"></div><div id="stage"></div>
    <details class="log" id="log"><summary>${icon("chev", "chev")}处理记录</summary>
      <div class="log-body"><div class="chat-main"><div id="timeline"></div></div><div class="hint-bottom" id="hint"></div></div></details></div>`;
  async function draw(force) {
    let t;
    try { t = await api("GET", "/tasks/" + id); }
    catch (e) { $app.innerHTML = `<div class="page-pad"><div class="box bad">${esc(problem(e))}</div></div>`; clearInterval(timer); return; }
    const [history, events] = await Promise.all([api("GET", `/tasks/${id}/waitpoints`), api("GET", `/tasks/${id}/events`)]);
    const key = [t.status, t.current_step, t.progress, t.waiting_for?.id, events.length, t.artifacts.length].join("|");
    if (key === shown && !force) return;
    const first = !shown;
    shown = key;
    const [state, cls] = clipState(t);
    const live = ["pending", "running", "waiting"].includes(t.status);
    document.querySelector("#crumbs > span:last-child").textContent = clipName(t);
    document.getElementById("head").innerHTML = `<div class="main"><h1>${esc(clipName(t))}</h1>
        <div class="s">${esc(clipKind(t))} · ${esc(t.created_by || "未署名")} · ${when(t.created_at).slice(0, 11)}</div></div>
      <span class="state ${cls}">${esc(state)}</span>
      ${live ? `<button class="ghost small" id="cancel" title="不做这条了">${icon("x")}取消</button>` : ""}`;
    document.getElementById("stepper").innerHTML = stepper(clipSteps(t, history));
    document.getElementById("timeline").innerHTML = timeline(t, events, history);
    document.getElementById("hint").textContent = `${t.id} · 第 ${t.attempt} 次执行`;
    bindTimeline();
    const stage = document.getElementById("stage");
    if (t.status === "waiting") {
      if (force || reviewFor !== t.waiting_for.id) {
        reviewFor = t.waiting_for.id;
        const own = ["clip.confirm_plan", "clip.review_video"].includes(t.waiting_for.view);
        stage.innerHTML = own ? `<div id="approval"></div>`
          : `<div class="review-wrap"><div class="review-body" id="approval"></div></div>`;
        renderReview(document.getElementById("approval"), t, () => draw(true));
      }
    } else {
      reviewFor = null;
      stage.innerHTML = clipStage(t, events);
    }
    bindTaskButtons(t, () => draw(true));
    if (!first) refreshSessions();
  }
  await draw(true);
  timer = setInterval(() => draw(false), 3000);
}

function minutes(fromIso) {
  const s = Math.max(0, (Date.now() - new Date(fromIso).getTime()) / 1000);
  return s < 60 ? `${Math.round(s)} 秒` : `${Math.floor(s / 60)} 分钟`;
}

// What the clip task shows while nobody needs to act: working, delivered, stopped.
function clipStage(t, events) {
  if (t.status === "pending" || t.status === "running") {
    const planned = events.some(e => e.kind === "decided");
    const doing = t.status === "pending" ? "排队中，前面还有视频在剪" : DOING[t.current_step] || "开始剪辑";
    const since = [...events].reverse().find(e => e.kind === "claimed" || e.kind === "decided")?.at || t.created_at;
    return `<div class="big-status"><span class="spin-ring"></span>
      <div class="t">${esc(doing)}…</div>
      <div class="s">${planned ? "出片大约 1 分钟" : "一般 3–5 分钟"}，已经 ${minutes(since)}。可以先去忙别的，好了会出现在“等你处理”。</div>
      ${t.cancel_requested ? `<div class="s">已请求取消，正在停下。</div>` : ""}</div>`;
  }
  if (t.status === "failed") {
    const first = String(t.error || "").split("\n")[0];
    return `<div class="big-status bad"><div class="big-icon">${icon("alert")}</div><div class="t">这条没剪完</div>
      <div class="s">${esc(ERROR_KIND[t.error_kind] || "出错了")}${first ? "：" + esc(first.slice(0, 120)) : ""}</div>
      <div class="s">做完的步骤都保存着，重试会从出错的地方接着做。</div>
      <button class="accent big" id="retry">${icon("retry")}重试</button></div>`;
  }
  if (t.status === "cancelled") return `<div class="big-status off"><div class="t">已取消</div>
    <a href="#/new/clip"><button>${icon("plus")}剪一条新视频</button></a></div>`;
  const video = t.artifacts.find(a => a.kind === "video");
  if (t.outcome !== "delivered" || !video) {
    return `<div class="big-status off"><div class="t">${esc(OUTCOME[t.outcome] || "没有交付")}</div>
      ${t.summary?.reason ? `<div class="s">原因：${esc(t.summary.reason)}</div>` : ""}
      <a href="#/new/clip"><button>${icon("plus")}剪一条新视频</button></a></div>`;
  }
  const others = t.artifacts.filter(a => a !== video);
  return `<div class="done-grid">
    <div class="phone"><div class="phone-frame"><video controls preload="metadata" src="${esc(video.url)}"></video></div></div>
    <div class="done-side"><div class="done-badge">${icon("check")}视频做好了</div>
      <p class="muted">${t.summary?.approved_by ? esc(t.summary.approved_by) + " 审核通过。" : ""}下载后就可以发布。</p>
      <a href="${esc(video.url)}" download="${esc(clipName(t))}.mp4"><button class="accent big">${icon("download")}下载视频</button></a>
      <span class="muted small">${(video.bytes / 1048576).toFixed(0)} MB · MP4 竖屏</span>
      <div class="done-links"><a href="#/new/clip">${icon("plus")}再剪一条</a>
        ${others.map(a => `<a href="${esc(a.url)}" download>${icon("file")}${a.kind === "plan" ? "分镜数据" : esc(a.kind)}</a>`).join("")}</div>
      ${(t.summary?.waived || []).length ? `<details class="more"><summary>${icon("chev")}审核时放行的提示（${t.summary.waived.length}）</summary>
        <div class="more-body small muted">${t.summary.waived.map(esc).join("<br>")}</div></details>` : ""}
    </div></div>`;
}

function files(list) {
  const first = ["video", "preview_video", "cover", "captions"];
  const rank = a => (first.indexOf(a.kind) + 1) || 99;  // the video first, data files last
  return [...list].sort((a, b) => rank(a) - rank(b)).map(a => {
    const name = { video: "成片", plan: "分镜（JSON）", cover: "封面", captions: "字幕文件", text: "文本", report: "文档",
      segments: "入库结果（JSON）", preview_video: "成片预览" }[a.kind] || a.kind;
    const player = a.mime.startsWith("video/") && !a.nopreview ? `<video controls preload="metadata" src="${esc(a.url)}"></video>` : "";
    return `${player}<div class="file-row"><span class="file-icon">${icon(a.mime.startsWith("video/") ? "video" : "doc")}</span>
      <div><div class="name">${esc(name)}</div><div class="size">${(a.bytes / 1048576).toFixed(1)} MB · ${esc(a.mime)}</div></div>
      <a class="dl" href="${esc(a.url)}" download>${icon("download")}下载</a></div>`;
  }).join("");
}

function summary(s) {
  if (!s) return "";
  const parts = [];
  if (s.qc_passed !== undefined) parts.push(`质检：${s.qc_passed ? "通过" : "未通过"}`);
  if (s.plan_version) parts.push(`分镜 v${s.plan_version}`);
  if (s.timeline_version) parts.push(`时间线 v${s.timeline_version}`);
  if (s.segments !== undefined) parts.push(`入库 ${s.segments} 段`);
  if (s.not_found?.length) parts.push(`没找到：${s.not_found.join("、")}`);
  if (s.approved_by) parts.push(`${s.approved_by} 批准`);
  const waived = (s.waived || []).map(w => `<li>${esc(w)}</li>`).join("");
  return `${parts.length ? `<div class="small muted">${esc(parts.join(" · "))}</div>` : ""}
    ${waived ? `<div class="box warn">审核时接受的提示项：<ul>${waived}</ul></div>` : ""}`;
}

// ---- review pages -------------------------------------------------------------------------------

async function decide(t, body, done) {
  const wp = t.waiting_for;
  try {
    await api("POST", `/tasks/${t.id}/decisions`, { waitpoint_id: wp.id, body, by: me(), client_request_id: `${wp.id}:${hash(JSON.stringify(body))}` });
    toast("已提交，任务继续执行");
    done();
  } catch (e) {
    if (e.status === 409) { toast("这个问题已经不是当前的问题了（可能别人已经处理过），已刷新。", true); done(); }
    else toast("不能提交：" + problem(e), true);
  }
}

function renderReview(el, t, done) {
  const wp = t.waiting_for;
  const view = wp.view;
  if (view === "clip.needs_input") return needsInput(el, t, done);
  if (view === "ingest.confirm_segments") return segmentReview(el, t, done);
  if (view === "clip.confirm_plan") return planReview(el, t, done);
  if (view === "clip.review_video") return videoReview(el, t, done);
  if (view === "generic.text_review") return textReview(el, t, done);
  return genericReview(el, t, done);
}

function needsInput(el, t, done) {
  const p = t.waiting_for.payload;
  el.innerHTML = `<h2>${esc(KEY.needs_input)}</h2><div class="box warn">${esc(p.question)}</div>
    <div class="row"><label>开始 <input id="start" placeholder="如 1:02:30" style="width:110px"></label>
      <label>结束 <input id="end" placeholder="如 1:10:00" style="width:110px"></label>
      <button class="primary" id="go">按这个时段继续</button><span class="spacer"></span>
      <button class="danger" id="stop">这场没讲这个商品，取消</button></div>`;
  el.querySelector("#go").onclick = () => decide(t, { start: el.querySelector("#start").value.trim(),
    end: el.querySelector("#end").value.trim() }, done);
  el.querySelector("#stop").onclick = () => decide(t, { action: "cancel" }, done);
}

function list_(items, cls, head) {
  return items && items.length ? `<div class="box ${cls}">${head}<ul>${items.map(i => `<li>${esc(i)}</li>`).join("")}</ul></div>` : "";
}

// ---- 确认方案 and 审核成片 (spec 5.4, 5.5), made to be read at a glance ---------------------------------
// The plan reads like a script: numbered lines and their length. Problems show only where they are;
// grey notes are folded away. One big button does the expected thing; editing opens when a line is clicked.

// What the automatic review says about each line: must (red), warn (amber), note (grey, folded away).
function lineIssues(p) {
  const out = {}, notes = [];
  const add = (seq, text, level) => {
    if (seq == null) return;
    const o = (out[seq] ||= { level: "warn", items: [] });
    if (!o.items.includes(text)) o.items.push(text);
    if (level === "must") o.level = "must";
  };
  (p.must_fix || []).forEach(m => { const n = +(String(m).match(/镜头\s*(\d+)/) || [])[1]; add(n || null, m.replace(/^镜头\s*\d+：/, ""), "must"); });
  (p.review?.findings || []).forEach(f => {
    if (f.severity === "note") notes.push((f.seq ? `第 ${f.seq} 句：` : "") + f.detail);
    else add(f.seq, f.detail, "warn");
  });
  (p.may_waive || []).forEach(m => {  // open warnings the reviewer may accept (also shown at the video)
    const n = +(String(m).match(/镜头\s*(\d+)/) || [])[1];
    add(n || null, String(m).replace(/^镜头\s*\d+：/, ""), "warn");
  });
  return { bySeq: out, notes };
}

function lineCard(s, issue, { trim = false, start = null } = {}) {
  const alts = s.alternates?.length ? `<label class="mini-field"><span>画面</span><select class="alt"><option value="">用现在的</option>
      ${s.alternates.map((a, i) => `<option value="${i}">换成备选 ${i + 1}</option>`).join("")}</select></label>` : "";
  const nudge = which => `<span class="nudge" data-which="${which}"><button type="button" data-d="-0.5" title="提前 0.5 秒">−</button>
      <b>0</b><button type="button" data-d="0.5" title="推后 0.5 秒">+</button></span>`;
  return `<li class="line ${issue ? issue.level : ""}" data-seq="${s.seq}" ${start != null ? `data-start="${start}"` : ""}>
    <div class="line-top"><span class="n">${s.seq}</span><span class="txt">${esc(s.caption)}</span>
      <span class="dur">${(s.duration_ms / 1000).toFixed(1)}″</span></div>
    ${issue ? `<div class="line-issue">${icon("alert")}${issue.items.map(esc).join("；")}</div>` : ""}
    <div class="line-edit">
      <label class="mini-field wide"><span>字幕</span><input class="caption" value="${esc(s.caption)}" data-orig="${esc(s.caption)}"></label>
      ${alts}
      ${trim && s.clip ? `<div class="mini-field"><span>剪辑点</span><div class="nudges">开头 ${nudge("in")} 结尾 ${nudge("out")}</div></div>` : ""}
      <button type="button" class="del-btn">${icon("x")}删掉这句</button>
    </div></li>`;
}

// The edits made in the lines, in the Decision's terms (caption, asset, cut, delete).
function collectEdits(el, shots) {
  const out = [];
  el.querySelectorAll(".line[data-seq]").forEach(li => {
    const seq = +li.dataset.seq, s = shots.find(x => x.seq === seq);
    const cap = li.querySelector(".caption"), alt = li.querySelector(".alt"), del = li.classList.contains("deleted");
    const d = w => +(li.querySelector(`.nudge[data-which="${w}"] b`)?.textContent || 0);
    const tin = d("in"), tout = d("out");
    const changed = cap && cap.value.trim() && cap.value.trim() !== cap.dataset.orig;
    li.classList.toggle("changed", !del && (!!changed || !!alt?.value || !!(tin || tout)));
    if (del) { out.push({ kind: "delete", seq }); return; }
    if (changed) out.push({ kind: "caption", seq, value: cap.value.trim() });
    if (alt?.value) out.push({ kind: "asset", seq, value: +alt.value });
    if (s?.clip && (tin || tout)) {
      const inMs = Math.max(0, s.clip.in_ms + tin * 1000), outMs = s.clip.out_ms + tout * 1000;
      if (outMs - inMs > 500) out.push({ kind: "cut", seq, value: { in_ms: inMs, out_ms: outMs } });
    }
  });
  return out;
}

function checkLine(p, issues) {
  const must = p.must_fix?.length || 0, warn = Object.values(issues.bySeq).filter(x => x.level === "warn").length;
  if (must) return `<span class="chk bad">${icon("x")}有 ${must} 处必须改（标红的句子）</span>`;
  if (warn) return `<span class="chk warn">${icon("alert")}有 ${warn} 处请你看一下（标黄的句子）</span>`;
  return `<span class="chk ok">${icon("check")}自动检查没发现问题</span>`;
}

function decideBar(wp, p, goLabel) {
  return `<div class="decide">
    <div class="decide-why" hidden><span>还有提示没改。如果没问题，写一句原因：</span><input id="why" placeholder="如：主播说的就是这个意思"></div>
    <div class="decide-reject" hidden><span>为什么不做这条？</span><input id="reject-why" placeholder="写一句原因">
      <button class="danger" id="reject-go">确定不做</button></div>
    <div class="decide-row">
      ${wp.actions.includes("reject") ? `<button class="link-btn" id="reject-open">不做这条了</button>` : ""}
      <span class="spacer"></span>
      <button class="ghost" id="undo" hidden>撤销修改</button>
      <button class="accent big" id="go" data-label="${esc(goLabel)}">${icon("check")}${esc(goLabel)}</button>
    </div></div>`;
}

function bindDecide(el, t, shots, done, { onLineClick } = {}) {
  const wp = t.waiting_for, p = wp.payload, v = wp.subject_version, go = el.querySelector("#go");
  const blocked = !wp.actions.includes("approve");
  const refresh = () => {
    const n = collectEdits(el, shots).length;
    el.querySelector("#undo").hidden = !n;
    if (n) { go.disabled = false; go.innerHTML = `${icon("edit")}按修改重新生成（${n} 处）`; }
    else { go.disabled = blocked; go.innerHTML = `${icon("check")}${blocked ? "先改掉标红的句子" : go.dataset.label}`; }
  };
  el.querySelectorAll(".line").forEach(li => {
    li.querySelector(".line-top").addEventListener("click", () => {
      if (wp.actions.includes("edit")) {
        el.querySelectorAll(".line.open").forEach(o => { if (o !== li) o.classList.remove("open"); });
        li.classList.toggle("open");
      }
      onLineClick?.(li);
    });
    li.querySelectorAll("input, select").forEach(i => { i.oninput = refresh; i.onchange = refresh; });
    li.querySelector(".del-btn")?.addEventListener("click", () => {
      li.classList.toggle("deleted");
      li.querySelector(".del-btn").innerHTML = li.classList.contains("deleted") ? `${icon("retry")}恢复这句` : `${icon("x")}删掉这句`;
      refresh();
    });
    li.querySelectorAll(".nudge button").forEach(b => b.addEventListener("click", () => {
      const out = b.parentElement.querySelector("b");
      out.textContent = String(Math.max(-2, Math.min(2, +out.textContent + +b.dataset.d)));
      refresh();
    }));
  });
  el.querySelector("#undo").onclick = () => {
    el.querySelectorAll(".caption").forEach(c => { c.value = c.dataset.orig; });
    el.querySelectorAll(".alt").forEach(a => { a.value = ""; });
    el.querySelectorAll(".nudge b").forEach(b => { b.textContent = "0"; });
    el.querySelectorAll(".line.deleted").forEach(li => { li.classList.remove("deleted"); li.querySelector(".del-btn").innerHTML = `${icon("x")}删掉这句`; });
    refresh();
  };
  go.onclick = () => {
    const edits = collectEdits(el, shots);
    if (edits.length) return decide(t, { verdict: "edit", version: v, edits }, done);
    const why = el.querySelector("#why");
    if (p.may_waive?.length && !why.value.trim()) {
      el.querySelector(".decide-why").hidden = false;
      why.focus();
      return;
    }
    decide(t, { verdict: "approve", version: v, reason: why.value.trim() }, done);
  };
  el.querySelector("#reject-open")?.addEventListener("click", () => {
    const box = el.querySelector(".decide-reject");
    box.hidden = !box.hidden;
    if (!box.hidden) el.querySelector("#reject-why").focus();
  });
  el.querySelector("#reject-go")?.addEventListener("click", () => {
    const why = el.querySelector("#reject-why").value.trim();
    if (!why) return toast("请写一句为什么不做", true);
    decide(t, { verdict: "reject", version: v, reason: why }, done);
  });
  refresh();
}

function notesFold(notes) {
  return notes.length ? `<details class="more notes"><summary>${icon("chev")}参考意见（${notes.length} 条，不影响出片）</summary>
    <div class="more-body">${notes.map(n => `<div class="small muted">${esc(n)}</div>`).join("")}</div></details>` : "";
}

function planReview(el, t, done) {
  const wp = t.waiting_for, p = wp.payload, plan = p.plan || {}, shots = plan.shots || [];
  const issues = lineIssues(p), total = shots.reduce((n, s) => n + s.duration_ms, 0);
  el.innerHTML = `<div class="review-wrap simple">
    <div class="review-body">
      <h2 class="rv-title">看看这条视频会说什么</h2>
      <div class="rv-sum"><span>共 ${shots.length} 句 · 约 ${Math.round(total / 1000)} 秒</span>${checkLine(p, issues)}</div>
      ${p.error ? `<div class="box bad">${esc(p.error)}</div>` : ""}
      <ol class="lines">${shots.map(s => lineCard(s, issues.bySeq[s.seq])).join("")}</ol>
      ${wp.actions.includes("edit") ? `<p class="hint">点一句可以改字幕、换画面或删掉。</p>` : ""}
      ${notesFold(issues.notes)}
    </div>
    ${decideBar(wp, p, "确认，开始出片")}</div>`;
  bindDecide(el, t, shots, done);
}

function videoReview(el, t, done) {
  const wp = t.waiting_for, p = wp.payload, shots = p.plan?.shots || [];
  const issues = lineIssues(p), qc = (p.qc?.checks || []).filter(c => c.severity === "fail" || c.severity === "warn");
  const video = (wp.previews || []).find(a => a.mime?.startsWith("video/"));
  const starts = [];
  shots.reduce((at, s) => { starts.push(at / 1000); return at + s.duration_ms; }, 0);
  el.innerHTML = `<div class="review-wrap simple">
    <div class="review-body"><div class="review-grid">
      <div class="phone">${video ? `<div class="phone-frame"><video id="pv" controls preload="metadata" src="${esc(video.url)}"></video></div>`
        : `<div class="box warn">没有成片预览。</div>`}</div>
      <div>
        <h2 class="rv-title">这条视频可以交付吗？</h2>
        <div class="rv-sum">${qc.length ? `<span class="chk warn">${icon("alert")}${qc.map(c => esc(c.detail || c.id)).join("；")}</span>`
          : `<span class="chk ok">${icon("check")}画面、声音、尺寸都检查过了</span>`}${(issues.notes.length || Object.keys(issues.bySeq).length) ? checkLine(p, issues) : ""}</div>
        ${p.error ? `<div class="box bad">${esc(p.error)}</div>` : ""}
        <div class="rv-sub">想改哪里？点一句，视频会跳到那里${p.rounds_left !== undefined ? `（还可以改 ${p.rounds_left} 次）` : ""}</div>
        <ol class="lines compact">${shots.map((s, i) => lineCard(s, issues.bySeq[s.seq], { trim: true, start: starts[i] })).join("")}</ol>
        ${notesFold(issues.notes)}
      </div></div></div>
    ${decideBar(wp, p, "没问题，交付")}</div>`;
  const pv = el.querySelector("#pv");
  bindDecide(el, t, shots, done, { onLineClick: li => {
    if (!pv) return;
    pv.currentTime = +li.dataset.start + 0.05;
    pv.play().catch(() => {});
  } });
  if (!pv) return;
  pv.ontimeupdate = () => {
    let cur = null;
    el.querySelectorAll(".line[data-start]").forEach(c => { if (+c.dataset.start <= pv.currentTime) cur = c; });
    el.querySelectorAll(".line.playing").forEach(c => { if (c !== cur) c.classList.remove("playing"); });
    cur?.classList.add("playing");
  };
}

// Any workflow's text review. Payload {text, heading?, error?}; the buttons are the actions offered:
// approve, edit (submit the changed text), revise (have it rewritten from the comments), reject.
function textReview(el, t, done) {
  const wp = t.waiting_for, p = wp.payload, can = a => wp.actions.includes(a);
  const rows = Math.min(24, Math.max(5, (p.text || "").split(/\n/).length + 1));  // the text, up to a screen
  el.innerHTML = `<h2>${esc(p.heading || KEY[wp.key] || wp.key)} · v${wp.subject_version}</h2>
    ${p.error ? `<div class="box bad">上次的提交没有被接受：${esc(p.error)}</div>` : ""}
    <textarea id="text" rows="${rows}" ${can("edit") ? "" : "readonly"}>${esc(p.text)}</textarea>
    <label class="field" style="margin-top:8px"><span>${can("revise") ? "意见（要求重写时必填：哪里要改、怎么改）" : "理由 / 备注"}</span>
      <textarea id="reason" rows="2"></textarea></label>
    <div class="row">${can("approve") ? '<button class="primary" id="approve">批准</button>' : ""}
      ${can("edit") ? '<button id="edit" disabled>按我改的文字再审一次</button>' : ""}
      ${can("revise") ? '<button id="revise">按意见重写</button>' : ""}
      <span class="spacer"></span>${can("reject") ? '<button class="danger" id="reject">驳回</button>' : ""}</div>`;
  const v = wp.subject_version, r = () => el.querySelector("#reason").value.trim(), text = el.querySelector("#text");
  const on = (id, fn) => { const b = el.querySelector("#" + id); if (b) b.onclick = fn; };
  text.oninput = () => {  // changed text is submitted as an edit, never approved by mistake
    const changed = text.value !== p.text, b = el.querySelector("#edit"), a = el.querySelector("#approve");
    if (b) b.disabled = !changed;
    if (a) { a.disabled = changed; a.title = changed ? "文字改过了：请点“按我改的文字再审一次”" : ""; }
  };
  on("approve", () => decide(t, { verdict: "approve", version: v, reason: r() }, done));
  on("edit", () => decide(t, { verdict: "edit", version: v, text: text.value, reason: r() }, done));
  on("revise", () => r() ? decide(t, { verdict: "revise", version: v, reason: r() }, done) : toast("请先写意见", true));
  on("reject", () => decide(t, { verdict: "reject", version: v, reason: r() }, done));
}

function genericReview(el, t, done) {
  const wp = t.waiting_for;
  el.innerHTML = `<h2>${esc(KEY[wp.key] || wp.key)}</h2><pre>${esc(JSON.stringify(wp.payload, null, 1))}</pre>
    <label class="field"><span>回答（JSON）</span><textarea id="body" rows="4">${esc(JSON.stringify({ version: wp.subject_version }))}</textarea></label>
    <div class="row">${wp.actions.map(a => `<button data-a="${esc(a)}">${esc(VERDICT[a] || a)}</button>`).join("")}</div>`;
  el.querySelectorAll("[data-a]").forEach(b => b.onclick = () => {
    let extra;
    try { extra = JSON.parse(el.querySelector("#body").value || "{}"); } catch { return toast("JSON 格式不对", true); }
    decide(t, { verdict: b.dataset.a, ...extra }, done);
  });
}

// ---- material intake (phase 4) -----------------------------------------------------------------

// Confirm what ingestion found in one file: change a time, change the product, drop a segment or
// add one, then send the corrected list back (it is asked again as the next version), or approve.
function segmentReview(el, t, done) {
  const wp = t.waiting_for, p = wp.payload, replay = p.kind === "replay";
  const name = p.asset.split(/[\\/]/).pop();
  const opts = sel => p.products.map(x => `<option ${x === sel ? "selected" : ""}>${esc(x)}</option>`).join("");
  const row = (g, ref) => `<tr data-ref="${ref ?? ""}">
      <td>${ref === null ? "新" : ref + 1}</td>
      <td><select class="product">${opts(g.product)}</select></td>
      <td><input class="start" value="${esc(g.start_ms === undefined ? "" : clock(g.start_ms))}" style="width:84px"></td>
      <td><input class="end" value="${esc(g.end_ms === undefined ? "" : clock(g.end_ms))}" style="width:84px"></td>
      <td class="small">${g.end_ms ? secs(g.end_ms - g.start_ms) : ""}</td>
      <td class="small">${replay
        ? `${(g.evidence || []).map(q => `<div>「${esc(q)}」</div>`).join("")}
           ${g.text ? `<details><summary class="muted">这段说了什么</summary>${esc(g.text)}</details>` : ""}`
        : `${esc(SHOT[g.shot_type] || g.shot_type || "")} · ${esc(g.color || "")} · ${esc(QUALITY[g.quality] || "")}`}</td>
      <td><input type="checkbox" class="drop" title="删掉这一段"></td>
      ${p.media_url ? `<td><button class="small play" title="从这一段的开始播放">▶</button></td>` : ""}</tr>`;
  el.innerHTML = `
    <div class="row"><h2 style="margin:0">${esc(KEY.confirm_segments)} · v${wp.subject_version}</h2>
      <span class="muted small">${replay ? "直播回放" : "实拍素材"} · ${esc(name)} · ${clock(p.duration_ms)}</span></div>
    ${p.error ? `<div class="box bad">上次的提交没有被接受：${esc(p.error)}</div>` : ""}
    ${p.not_found?.length ? `<div class="box warn">这个文件里没找到：${p.not_found.map(esc).join("、")}</div>` : ""}
    ${replay ? `<div class="box">这里只核对<b>讲的是不是这款</b>和起止时间。画面不好（主播在吃东西、别人在画外讲）也请保留：
      确认后系统会把这段<b>逐句切开</b>放进知识库，每句单独判断画面，画面不能用的句子只当声音用。
      只有讲的不是这款、或者根本没在讲商品，才删除。</div>` : ""}
    <p class="small muted">${replay ? "每一段是主播在讲某一款的时段。" : ""}确认后，剪辑时选这款就能直接用这些片段。
      时间写成 1:02:30。${p.media_url ? "点 ▶ 从那一段的开始播放。" : ""}</p>
    ${p.media_url ? `<video id="src" controls preload="metadata" src="${esc(p.media_url)}" style="max-height:300px"></video>` : ""}
    <table><thead><tr><th>#</th><th>商品</th><th>开始</th><th>结束</th><th>时长</th>
      <th>${replay ? "依据（主播原话）" : "镜头 · 颜色 · 清晰度"}</th><th>删除</th>${p.media_url ? "<th></th>" : ""}</tr></thead>
      <tbody>${p.segments.map((g, i) => row(g, i)).join("")}</tbody></table>
    <div class="row"><button id="add" class="small">+ 添加一段</button></div>
    <label class="field" style="margin-top:8px"><span>理由 / 备注</span><input id="reason"></label>
    <div class="row"><button class="primary" id="approve">确认入库</button>
      <button id="edit" disabled>按修改后的再看一次</button>
      <span class="spacer"></span><button class="danger" id="reject">整份不要</button></div>`;
  const body = el.querySelector("tbody"), v = wp.subject_version, r = () => el.querySelector("#reason").value.trim();
  const current = () => [...body.querySelectorAll("tr")].filter(tr => !tr.querySelector(".drop").checked).map(tr => ({
    ...(tr.dataset.ref === "" ? {} : { ref: +tr.dataset.ref }), product: tr.querySelector(".product").value,
    start: tr.querySelector(".start").value.trim(), end: tr.querySelector(".end").value.trim() }));
  const original = JSON.stringify(current());
  const changed = () => {
    const c = JSON.stringify(current()) !== original;
    el.querySelector("#edit").disabled = !c;
    el.querySelector("#approve").disabled = c;
    el.querySelector("#approve").title = c ? "改过了：请点“按修改后的再看一次”" : "";
  };
  body.oninput = body.onchange = changed;
  body.onclick = e => {  // ▶ plays from the start time in that row (as edited)
    if (!e.target.classList.contains("play")) return;
    const v = el.querySelector("#src"), at = e.target.closest("tr").querySelector(".start").value.trim();
    const parts = at.split(":").map(Number);
    if (!v || parts.some(isNaN)) return;
    v.currentTime = parts.reduce((acc, x) => acc * 60 + x, 0);
    v.play();
  };
  el.querySelector("#add").onclick = () => { body.insertAdjacentHTML("beforeend", row({ product: p.products[0] }, null)); changed(); };
  el.querySelector("#approve").onclick = () => decide(t, { verdict: "approve", version: v, reason: r() }, done);
  el.querySelector("#edit").onclick = () => decide(t, { verdict: "edit", version: v, segments: current(), reason: r() }, done);
  el.querySelector("#reject").onclick = () => {  // throws the whole file away: ask first, and why
    const why = r() || (window.prompt(replay
      ? "整份不要：这个文件的所有片段都不会入库，也不会切句子进知识库。\n画面不好不用删，只有讲的都不是这些商品才选这个。\n\n请写一句原因："
      : "整份不要：这个文件不会入库。请写一句原因：") || "").trim();
    if (!why) return;
    decide(t, { verdict: "reject", version: v, reason: why }, done);
  };
}

// 素材库: pick a product, get every processed segment of it with its file and time range.
async function libraryPage(product) {
  let products;
  try { products = await api("GET", "/library/products"); }
  catch (e) {
    $app.innerHTML = pageHeader("素材库") + `<div class="page-body"><div class="box bad">素材库没有启动：${esc(problem(e))}<br>
      先运行 <code>python -m clipflow.library migrate</code>，再重启工作台。</div></div>`;
    return;
  }
  product = product || products.find(x => x.sell_blocks + x.shots)?.product || products[0]?.product || "";
  const owner = APPS.find(a => (a.pages || []).some(pg => pg.route === "library"));
  const crumb = owner ? `<a href="#/">首页</a><span class="sep">/</span><a href="#/app/${esc(owner.id)}">${esc(owner.name)}</a><span class="sep">/</span><span>素材库</span>` : "";
  $app.innerHTML = `<div class="page">${pageHeader(`${tile("library", toneOf(owner))}<span>素材库</span>`,
      "选一款商品，召回已经处理过的直播讲解段和实拍镜头", `<a href="#/new/ingest"><button>${icon("upload")}登记新素材</button></a>`, crumb)}
    <div class="page-body">
      <div class="row" style="margin-bottom:12px"><select id="product" style="min-width:320px">
        ${products.map(x => `<option value="${esc(x.product)}" ${x.product === product ? "selected" : ""}>${esc(x.product)}
          （讲解 ${x.sell_blocks} 段 · 实拍 ${x.shots} 段 · ${x.files} 个文件）</option>`).join("")}</select></div>
      <div id="player"></div><div id="rows"><p class="muted">加载中…</p></div></div></div>`;
  document.getElementById("product").onchange = e => { location.hash = "#/library/" + encodeURIComponent(e.target.value); };
  if (!product) { document.getElementById("rows").innerHTML = `<div class="empty">还没有商品资料。</div>`; return; }
  let rows;
  try { rows = await api("GET", "/library/segments?product=" + encodeURIComponent(product)); }
  catch (e) { document.getElementById("rows").innerHTML = `<div class="box bad">${esc(problem(e))}</div>`; return; }
  document.getElementById("rows").innerHTML = rows.length ? `<div class="table-wrap"><table><thead><tr><th>类型</th><th>文件</th>
      <th>时段</th><th>内容</th><th>确认</th><th></th></tr></thead><tbody>
    ${rows.map((g, i) => `<tr><td>${g.kind === "sell_block" ? icon("video") + " 直播讲解" : icon("file") + " 实拍镜头"}</td>
      <td class="small" title="${esc(g.path)}">${esc(fileName(g.path))}</td>
      <td class="small">${clock(g.start_ms)}–${clock(g.end_ms)}<br><span class="muted">${secs(g.end_ms - g.start_ms)}</span></td>
      <td class="small">${g.kind === "sell_block" ? (g.evidence || []).slice(0, 2).map(q => `「${esc(q)}」`).join("<br>")
        : `${esc(SHOT[g.shot_type] || g.shot_type || "")} · ${esc(g.color || "")} · ${esc(QUALITY[g.quality] || "")}`}</td>
      <td>${g.confirmed ? `<span class="badge succeeded">${esc(g.confirmed_by || "已确认")}</span>` : `<span class="badge pending">未确认</span>`}</td>
      <td><button class="small" data-i="${i}">看</button></td></tr>`).join("")}</tbody></table></div>`
    : `<div class="empty">素材库里还没有「${esc(product)}」的片段。<br>到“新建任务”选“素材入库”登记回放或实拍素材，
       或运行 <code>python -m workflows.ingest scan material</code>。</div>`;
  document.querySelectorAll("[data-i]").forEach(b => b.onclick = () => {
    const g = rows[+b.dataset.i], start = g.start_ms / 1000, end = g.end_ms / 1000;
    document.getElementById("player").innerHTML = `<div class="card"><h2>${icon("video")}${esc(fileName(g.path))}
      <span class="muted small">${clock(g.start_ms)}–${clock(g.end_ms)}</span></h2>
      <div class="two">${g.frame_url ? `<img src="${esc(g.frame_url)}" style="max-width:100%;max-height:320px;border-radius:10px">` : "<div></div>"}
      <video controls preload="metadata" src="${esc(g.media_url)}#t=${start},${end}" style="max-height:320px;width:auto"></video></div>
      <div class="small muted" style="margin-top:8px">视频从这一段的开头播放。手机拍的 HEVC（.mov）素材有的浏览器放不了，看截图即可。</div></div>`;
    $app.parentElement.scrollTo({ top: 0, behavior: "smooth" });
  });
}

// ---- 运行状态: are the workers there, what is queued, what needs attention ----------------------

let health = null;  // the last /health answer, refreshed in the background
function problems() {  // what stops work (not "waiting for review", which is normal)
  return (health?.warnings || []).filter(w => w.kind !== "waiting_review");
}
async function refreshHealth() {
  try {
    const r = await fetch("/api/v1/health");
    health = await r.json();
  } catch { health = { warnings: [{ kind: "database", message: "工作台服务连不上" }] }; }
  const waiting = (health.queues || []).reduce((n, q) => n + q.waiting, 0);
  document.title = (waiting ? `（${waiting} 待处理）` : "") + PLATFORM.name;
  document.querySelector('[data-nav="status"]')?.classList.toggle("alert", problems().length > 0);
  const count = document.getElementById("todo-count");
  if (count) count.textContent = waiting || "";
  if (APPS.length) drawApps();
}

function ago(seconds) {
  if (seconds == null) return "";
  const s = Math.round(seconds);
  return s < 60 ? `${s} 秒前` : s < 3600 ? `${Math.floor(s / 60)} 分钟前` : `${Math.floor(s / 3600)} 小时前`;
}

async function statusPage() {
  async function draw() {
    await refreshHealth();
    const h = health;
    $app.innerHTML = `<div class="page">${pageHeader("运行状态", h.checked_at ? "检查于 " + when(h.checked_at) : "")}
      <div class="page-body">
      ${h.database === "down" ? `<div class="box bad">数据库连不上：${esc(h.error || "")}</div>` : ""}
      ${problems().map(w => `<div class="box bad">${icon("alert")} ${esc(w.message)}</div>`).join("")
        || (h.database === "ok" ? `<div class="box ok">${icon("check")} 一切正常：每种任务都有执行进程在运行。</div>` : "")}
      <div class="card"><h2>${icon("list")}任务队列</h2><div class="table-wrap"><table><thead><tr><th>类型</th><th>排队</th><th>运行中</th>
        <th>稍后继续</th><th>待审核</th><th>最久排队</th><th>24 小时失败</th><th>执行进程</th></tr></thead><tbody>
        ${(h.queues || []).map(q => `<tr><td>${icon(FLOW_ICON[q.type] || "spark")} ${esc(WORKFLOW[q.type] || q.type)} <span class="muted small">${esc(q.type)}</span></td>
          <td>${q.pending}</td><td>${q.running}</td><td>${q.deferred || 0}</td>
          <td>${q.waiting ? `<a href="#/">${q.waiting}</a>` : 0}</td>
          <td>${q.oldest_pending_s == null ? "" : ago(q.oldest_pending_s).replace("前", "")}</td>
          <td>${q.failed_24h ? `<span style="color:var(--error-700)">${q.failed_24h}</span>` : 0}</td>
          <td>${q.workers.length ? q.workers.length + " 个" : `<span class="badge failed">没有</span>`}</td></tr>`).join("")}
        </tbody></table></div></div>
      ${(h.checks || []).length ? `<div class="card"><h2>${icon("activity")}检查 <span class="muted small">${h.checks_at ? when(h.checks_at) : ""}（每 5 分钟）</span></h2>
        <div class="table-wrap"><table><tbody>${h.checks.map(c => `<tr><td style="width:120px">${esc(c.name)}</td>
          <td style="width:90px">${c.ok ? `<span class="badge succeeded">正常</span>` : `<span class="badge failed">有问题</span>`}</td>
          <td class="small">${esc(c.message)}</td></tr>`).join("")}</tbody></table></div></div>` : ""}
      <div class="card"><h2>${icon("spark")}执行进程</h2>${(h.workers || []).length ? `<div class="table-wrap"><table><thead><tr><th>进程</th>
        <th>处理的类型</th><th>状态</th><th>最后报到</th><th>正在跑</th></tr></thead><tbody>
        ${h.workers.map(w => `<tr><td class="small">${esc(w.name)}</td><td>${w.types.map(t => esc(WORKFLOW[t] || t)).join("、")}</td>
          <td>${w.alive ? `<span class="badge running">在线</span>` : w.stopped_at ? `<span class="badge cancelled">已停止</span>`
            : `<span class="badge failed">失联</span>`}</td>
          <td class="small">${ago(w.silent_s)}</td>
          <td class="small">${w.current_task ? `<a href="#/task/${esc(w.current_task)}">${esc(w.current_task)}</a>` : ""}</td></tr>`).join("")}
        </tbody></table></div>` : `<p class="muted">最近 24 小时没有执行进程报到。用 <code>python -m foundation.dev</code> 启动。</p>`}</div>
      ${(h.failures_24h || []).length ? `<div class="card"><h2>${icon("alert")}24 小时内的失败</h2>
        ${h.failures_24h.map(f => `<div>${esc(ERROR_KIND[f.error_kind] || f.error_kind)}：${f.n} 个</div>`).join("")}
        <p class="small muted">在任务列表里点“失败”查看，多数可以点重试继续。</p></div>` : ""}
      </div></div>`;
  }
  await draw();
  timer = setInterval(draw, 5000);
}

// ---- start --------------------------------------------------------------------------------------

const meInput = document.getElementById("me");
const avatar = () => { document.getElementById("avatar").textContent = (me() || "?").slice(0, 1).toUpperCase(); };
const layout = document.getElementById("layout");
let employee = null;
let qrListener;
let qrSdk;
const feishuSdk = "https://lf-package-cn.feishucdn.com/obj/feishu-static/lark/passport/qrcode/LarkSSOSDKWebQRCode-1.0.3.js";
const loginMessage = document.getElementById("login-message");
const loginHelp = {
  expired: "二维码已失效，请刷新后重新扫码。",
  cancelled: "你已取消授权，可以重新扫码。",
  tenant: "这个飞书账号不属于本平台绑定的企业。",
  failed: "飞书登录失败，请重试。持续失败时请联系管理员。",
};

function loadQrSdk() {
  if (qrSdk) return qrSdk;
  qrSdk = new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = feishuSdk;
    script.integrity = "sha384-cgHU8YSTJ/hj6owBq6pQekwkgTa+beNFQ7I5zWqs61hLt37lo743p3fzuKnn/nJ3";
    script.crossOrigin = "anonymous";
    script.referrerPolicy = "no-referrer";
    script.onload = () => typeof window.QRLogin === "function" ? resolve() : reject(new Error("SDK unavailable"));
    script.onerror = () => reject(new Error("SDK unavailable"));
    document.head.append(script);
  }).catch(err => { qrSdk = null; throw err; });
  return qrSdk;
}

async function showQr(message = "") {
  const box = document.getElementById("feishu-qr");
  const refresh = document.getElementById("refresh-qr");
  const fallback = document.getElementById("feishu-open");
  if (qrListener) window.removeEventListener("message", qrListener);
  refresh.disabled = true;
  fallback.hidden = true;
  box.replaceChildren();
  loginMessage.textContent = message || "正在加载二维码…";
  try {
    const { authorize_url } = await api("POST", "/auth/feishu/start");
    const target = new URL(authorize_url);
    fallback.href = target.href;
    fallback.hidden = false;
    await loadQrSdk();
    const qr = window.QRLogin({ id: box.id, goto: target.href, width: "250", height: "250" });
    qrListener = event => {
      const frame = box.querySelector("iframe");
      if (!frame || event.source !== frame.contentWindow || !qr.matchOrigin(event.origin)
          || !qr.matchData(event.data) || typeof event.data.tmp_code !== "string" || !event.data.tmp_code) return;
      window.removeEventListener("message", qrListener);
      target.searchParams.set("tmp_code", event.data.tmp_code);
      location.assign(target.href);
    };
    window.addEventListener("message", qrListener);
    loginMessage.textContent = message;
  } catch {
    loginMessage.textContent = "二维码加载失败，请刷新重试。";
  } finally {
    refresh.disabled = false;
  }
}

async function startWorkbench() {
  const session = await api("GET", "/auth/session");
  employee = session.user;
  const loginStatus = new URLSearchParams(location.search).get("login");
  if (!session.enabled && loginStatus === "setup") {
    document.getElementById("login").hidden = false;
    document.getElementById("login-description").textContent = "飞书扫码登录尚未启用。";
    loginMessage.textContent = "需由管理员配置企业飞书应用及回调地址，工作台目前可在本机使用。";
    document.getElementById("feishu-qr").hidden = true;
    document.getElementById("refresh-qr").hidden = true;
    document.getElementById("login-back").hidden = false;
    return;
  }
  if (session.enabled && !employee) {
    document.getElementById("login").hidden = false;
    if (loginStatus) history.replaceState(null, "", "/" + location.hash);
    document.getElementById("refresh-qr").onclick = () => showQr();
    await showQr(loginHelp[loginStatus] || "");
    return;
  }
  if (employee) {
    meInput.value = employee.name;
    meInput.readOnly = true;
    const logout = document.getElementById("logout");
    logout.hidden = false;
    logout.onclick = async () => {
      try {
        await api("POST", "/auth/logout");
        location.assign("/");
      } catch (e) { toast(problem(e), true); }
    };
  } else {
    document.getElementById("login-setup").hidden = false;
    try { meInput.value = localStorage.getItem("me") || ""; } catch { /* private mode */ }
    meInput.oninput = () => {
      try { localStorage.setItem("me", meInput.value.trim()); } catch { /* ignore */ }
      avatar();
    };
  }
  avatar();
  try { layout.classList.toggle("collapsed", localStorage.getItem("collapsed") === "1"); } catch { /* ignore */ }
  if (window.innerWidth < 760) layout.classList.add("collapsed");  // phones start with the sidebar folded
  document.getElementById("collapse").onclick = () => {
    layout.classList.toggle("collapsed");
    try { localStorage.setItem("collapsed", layout.classList.contains("collapsed") ? "1" : "0"); } catch { /* ignore */ }
  };
  layout.hidden = false;
  paintIcons();
  window.addEventListener("hashchange", route);
  await loadLabels();
  document.getElementById("brand-name").textContent = PLATFORM.name;
  document.getElementById("brand-logo").textContent = PLATFORM.name.slice(0, 1);
  document.title = PLATFORM.name;
  drawApps();
  refreshSessions();
  route();
  refreshHealth();
  setInterval(refreshHealth, 15000);
  setInterval(refreshSessions, 8000);
}

window.addEventListener("pageshow", event => { if (event.persisted) location.reload(); });
startWorkbench().catch(() => {
  document.getElementById("login").hidden = false;
  loginMessage.textContent = "工作台服务暂时无法连接。";
  const refresh = document.getElementById("refresh-qr");
  refresh.textContent = "重新连接";
  refresh.onclick = () => location.reload();
});
