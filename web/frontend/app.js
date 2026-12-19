const FALLBACK_EXAMPLES = [
  "第一食堂一楼洗手池下水道堵了，污水都溢出来了",
  "6号宿舍134室的空调坏了",
  "综合教学楼B区105的窗户关不严，风很大",
  "图书馆二楼阅览室的灯管一闪一闪的",
  "网络实验室的校园网连不上，整个楼层都上不了网",
  "3号宿舍楼210的马桶一直在漏水",
  "第十教学楼201教室的投影仪坏了，下午有课",
  "体育馆二楼的垃圾桶堆满了，有异味",
];

const SEVERITY_KEYS = ["urgent", "normal", "low"];
const SEVERITY_LABELS = { urgent: "紧急", normal: "普通", low: "不急" };
const SEVERITY_CLASS = { 紧急: "urgent", 普通: "normal", 不急: "low" };
const CATEGORY_LABELS = [
  "水管维修", "电力维修", "木工维修", "电梯维修",
  "暖通维修", "网络维修", "保洁卫生", "其他报修",
];

const els = {
  description: document.getElementById("description"),
  charCount: document.getElementById("charCount"),
  extractBtn: document.getElementById("extractBtn"),
  exampleBtn: document.getElementById("exampleBtn"),
  extractError: document.getElementById("extractError"),
  resultCard: document.getElementById("resultCard"),
  location: document.getElementById("location"),
  facility: document.getElementById("facility"),
  category: document.getElementById("category"),
  reporter: document.getElementById("reporter"),
  phone: document.getElementById("phone"),
  locationBadge: document.getElementById("locationBadge"),
  facilityBadge: document.getElementById("facilityBadge"),
  categoryBadge: document.getElementById("categoryBadge"),
  severityGroup: document.getElementById("severityGroup"),
  severityConfidence: document.getElementById("severityConfidence"),
  submitBtn: document.getElementById("submitBtn"),
  resetBtn: document.getElementById("resetBtn"),
  submitError: document.getElementById("submitError"),
  submitSuccess: document.getElementById("submitSuccess"),
  refreshBtn: document.getElementById("refreshBtn"),
  ticketList: document.getElementById("ticketList"),
  totalCount: document.getElementById("totalCount"),
  categoryStats: document.getElementById("categoryStats"),
  severityStats: document.getElementById("severityStats"),
  toast: document.getElementById("toast"),
};

const state = {
  examples: [...FALLBACK_EXAMPLES],
  exampleIndex: 0,
  prediction: null,
  extracting: false,
  submitting: false,
  selectedSeverity: null,
  toastTimer: null,
};

function formatPercent(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return `${Math.round(number * 100)}%`;
}

function clearMessage(element) {
  element.hidden = true;
  element.textContent = "";
}

function showMessage(element, text) {
  element.textContent = text;
  element.hidden = false;
}

function showExtractError(text) {
  showMessage(els.extractError, text);
}

function showSubmitError(text) {
  clearMessage(els.submitSuccess);
  showMessage(els.submitError, text);
}

function showSubmitSuccess(text) {
  clearMessage(els.submitError);
  showMessage(els.submitSuccess, text);
}

function showToast(text, isError = false) {
  els.toast.textContent = text;
  els.toast.classList.toggle("error", isError);
  els.toast.hidden = false;
  window.clearTimeout(state.toastTimer);
  state.toastTimer = window.setTimeout(() => {
    els.toast.hidden = true;
  }, 2600);
}

async function api(url, options = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    throw new Error("无法连接服务，请确认后端已启动");
  }
  let payload = null;
  try {
    payload = await response.json();
  } catch (error) {
    payload = null;
  }
  if (!response.ok) {
    let detail = payload && (payload.detail ?? payload.message);
    if (Array.isArray(detail)) {
      detail = detail.map((item) => item.msg || JSON.stringify(item)).join("；");
    } else if (detail && typeof detail === "object") {
      detail = JSON.stringify(detail);
    }
    throw new Error(detail || `请求失败（HTTP ${response.status}）`);
  }
  return payload;
}

function updateCounter() {
  els.charCount.textContent = String(els.description.value.length);
}

function setLoading(extracting) {
  state.extracting = extracting;
  els.extractBtn.disabled = extracting;
  els.extractBtn.textContent = extracting ? "识别中…" : "🔍 智能提取";
}

function renderResult(prediction) {
  els.location.value = prediction.location || "";
  els.facility.value = prediction.facility || "";
  els.locationBadge.textContent = `置信度 ${formatPercent(prediction.location_confidence)}`;
  els.facilityBadge.textContent = `置信度 ${formatPercent(prediction.facility_confidence)}`;

  if (CATEGORY_LABELS.includes(prediction.category)) {
    els.category.value = prediction.category;
  }
  els.categoryBadge.textContent = `置信度 ${formatPercent(prediction.category_confidence)}`;

  const severityConfidence = {};
  if (Array.isArray(prediction.all_severities)) {
    for (const item of prediction.all_severities) {
      if (item && item.key) severityConfidence[item.key] = item.confidence;
    }
  }
  if (Array.isArray(prediction.severity_top3)) {
    for (const item of prediction.severity_top3) {
      if (item && item.key && severityConfidence[item.key] === undefined) {
        severityConfidence[item.key] = item.confidence;
      }
    }
  }
  state.selectedSeverity = prediction.severity_key || null;

  for (const button of els.severityGroup.querySelectorAll(".severity-btn")) {
    const key = button.dataset.key;
    button.classList.toggle("selected", key === state.selectedSeverity);
    const pct = button.querySelector(".severity-pct");
    if (pct) pct.textContent = formatPercent(severityConfidence[key] ?? 0);
  }
  for (const badge of els.severityConfidence.querySelectorAll(".badge")) {
    const key = badge.dataset.key;
    const label = SEVERITY_LABELS[key] || key;
    badge.textContent = `${label} ${formatPercent(severityConfidence[key] ?? 0)}`;
  }
  clearMessage(els.submitError);
  clearMessage(els.submitSuccess);
}

function selectSeverity(key) {
  if (!SEVERITY_KEYS.includes(key)) return;
  state.selectedSeverity = key;
  for (const button of els.severityGroup.querySelectorAll(".severity-btn")) {
    button.classList.toggle("selected", button.dataset.key === key);
  }
  clearMessage(els.submitError);
  clearMessage(els.submitSuccess);
}

async function extract() {
  if (state.extracting) return;
  clearMessage(els.extractError);
  const text = els.description.value.trim();
  if (!text) {
    showExtractError("请先输入报修问题的描述");
    els.description.focus();
    return;
  }
  if (text.length > 128) {
    showExtractError("问题描述不能超过 128 个字符");
    return;
  }
  setLoading(true);
  try {
    const prediction = await api("/api/extract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    state.prediction = prediction;
    renderResult(prediction);
    els.resultCard.hidden = false;
    els.resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    showExtractError(error.message || "识别失败，请稍后重试");
  } finally {
    setLoading(false);
  }
}

async function submitTicket() {
  if (state.submitting) return;
  clearMessage(els.submitError);
  clearMessage(els.submitSuccess);
  const text = els.description.value.trim();
  if (!text) {
    showSubmitError("请先输入报修问题的描述");
    return;
  }
  if (text.length > 128) {
    showSubmitError("问题描述不能超过 128 个字符");
    return;
  }
  const location = els.location.value.trim();
  const facility = els.facility.value.trim();
  const category = els.category.value;
  const severity = state.selectedSeverity;
  if (!location) {
    showSubmitError("请填写报修地点");
    els.location.focus();
    return;
  }
  if (!facility) {
    showSubmitError("请填写故障设施");
    els.facility.focus();
    return;
  }
  if (!CATEGORY_LABELS.includes(category)) {
    showSubmitError("请选择报修分类");
    return;
  }
  if (!severity) {
    showSubmitError("请选择紧急程度");
    return;
  }
  state.submitting = true;
  els.submitBtn.disabled = true;
  els.submitBtn.textContent = "提交中…";
  try {
    const ticket = await api("/api/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        location,
        facility,
        category,
        severity,
        reporter: els.reporter.value.trim(),
        phone: els.phone.value.trim(),
      }),
    });
    showSubmitSuccess(`报修提交成功！工单号：${ticket.id}`);
    showToast(`报修提交成功！工单号：${ticket.id}`);
    await Promise.all([loadTickets(), loadStats()]);
  } catch (error) {
    showSubmitError(error.message || "提交失败，请稍后重试");
    showToast(error.message || "提交失败", true);
  } finally {
    state.submitting = false;
    els.submitBtn.disabled = false;
    els.submitBtn.textContent = "✅ 提交报修";
  }
}

function resetForm() {
  els.description.value = "";
  updateCounter();
  clearMessage(els.extractError);
  clearMessage(els.submitError);
  clearMessage(els.submitSuccess);
  els.location.value = "";
  els.facility.value = "";
  els.locationBadge.textContent = "置信度 —";
  els.facilityBadge.textContent = "置信度 —";
  els.categoryBadge.textContent = "置信度 —";
  els.category.value = CATEGORY_LABELS[0];
  els.reporter.value = "";
  els.phone.value = "";
  state.prediction = null;
  state.selectedSeverity = null;
  for (const button of els.severityGroup.querySelectorAll(".severity-btn")) {
    button.classList.remove("selected");
    const pct = button.querySelector(".severity-pct");
    if (pct) pct.textContent = "0%";
  }
  for (const badge of els.severityConfidence.querySelectorAll(".badge")) {
    const key = badge.dataset.key;
    badge.textContent = `${SEVERITY_LABELS[key] || key} 0%`;
  }
  els.resultCard.hidden = true;
  els.description.focus();
}

async function loadExamples() {
  try {
    const examples = await api("/api/examples");
    if (Array.isArray(examples) && examples.length) {
      state.examples = examples;
    }
  } catch (error) {
    // Keep the embedded examples when the endpoint is unavailable.
  }
}

function useExample() {
  if (!state.examples.length) return;
  const text = state.examples[state.exampleIndex % state.examples.length];
  state.exampleIndex += 1;
  els.description.value = text;
  updateCounter();
  clearMessage(els.extractError);
  clearMessage(els.submitError);
  clearMessage(els.submitSuccess);
  extract();
}

function renderTickets(tickets) {
  els.ticketList.replaceChildren();
  if (!Array.isArray(tickets) || tickets.length === 0) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "暂无报修记录";
    els.ticketList.appendChild(empty);
    return;
  }
  for (const ticket of tickets) {
    const item = document.createElement("div");
    item.className = "ticket";
    item.title = ticket.text || "";

    const top = document.createElement("div");
    top.className = "ticket-top";
    const location = document.createElement("div");
    location.className = "ticket-location";
    location.textContent = ticket.location || "未填写地点";
    const severity = document.createElement("span");
    severity.className = `pill pill-${SEVERITY_CLASS[ticket.severity] || "normal"}`;
    severity.textContent = ticket.severity || "普通";
    top.append(location, severity);

    const meta = document.createElement("div");
    meta.className = "ticket-meta";
    meta.textContent = `${ticket.category || "其他报修"} · ${ticket.facility || "未知设施"}`;

    const bottom = document.createElement("div");
    bottom.className = "ticket-bottom";
    const time = document.createElement("span");
    time.className = "ticket-time";
    time.textContent = ticket.created_at || "";
    const status = document.createElement("span");
    status.className = "pill pill-status";
    status.textContent = ticket.status === "pending" ? "待处理" : (ticket.status || "待处理");
    bottom.append(time, status);

    item.append(top, meta, bottom);
    els.ticketList.appendChild(item);
  }
}

async function loadTickets() {
  try {
    const tickets = await api("/api/tickets?limit=20");
    renderTickets(tickets);
  } catch (error) {
    showToast(error.message || "加载报修记录失败", true);
  }
}

function renderBars(container, data, options) {
  container.replaceChildren();
  const entries = options.keys.map((key) => [
    options.labelOf ? options.labelOf(key) : key,
    Number((data || {})[key]) || 0,
  ]);
  const maxValue = Math.max(1, ...entries.map(([, value]) => value));
  for (const [label, value] of entries) {
    const row = document.createElement("div");
    row.className = "bar-row";
    const labelEl = document.createElement("span");
    labelEl.className = "bar-label";
    labelEl.textContent = label;
    labelEl.title = label;
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = `bar-fill ${options.classOf ? options.classOf(label) : ""}`.trim();
    fill.style.width = `${(value / maxValue) * 100}%`;
    track.appendChild(fill);
    const valueEl = document.createElement("span");
    valueEl.className = "bar-value";
    valueEl.textContent = String(value);
    row.append(labelEl, track, valueEl);
    container.appendChild(row);
  }
}

async function loadStats() {
  try {
    const stats = await api("/api/stats");
    els.totalCount.textContent = String(stats.total ?? 0);
    renderBars(els.categoryStats, stats.by_category, { keys: CATEGORY_LABELS });
    renderBars(els.severityStats, stats.by_severity, {
      keys: ["紧急", "普通", "不急"],
      classOf: (label) => `severity-${SEVERITY_CLASS[label] || "normal"}`,
    });
  } catch (error) {
    showToast(error.message || "加载统计信息失败", true);
  }
}

async function refreshAll() {
  els.refreshBtn.disabled = true;
  try {
    await Promise.all([loadTickets(), loadStats()]);
  } finally {
    els.refreshBtn.disabled = false;
  }
}

function bindEvents() {
  els.description.addEventListener("input", updateCounter);
  els.description.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      extract();
    }
  });
  els.extractBtn.addEventListener("click", extract);
  els.exampleBtn.addEventListener("click", useExample);
  els.submitBtn.addEventListener("click", submitTicket);
  els.resetBtn.addEventListener("click", resetForm);
  els.refreshBtn.addEventListener("click", refreshAll);
  els.severityGroup.addEventListener("click", (event) => {
    const button = event.target.closest(".severity-btn");
    if (button) selectSeverity(button.dataset.key);
  });
  for (const element of [els.location, els.facility, els.category, els.reporter, els.phone]) {
    element.addEventListener("input", () => {
      clearMessage(els.submitError);
      clearMessage(els.submitSuccess);
    });
  }
  els.category.addEventListener("change", () => {
    clearMessage(els.submitError);
    clearMessage(els.submitSuccess);
  });
}

async function init() {
  bindEvents();
  updateCounter();
  els.category.value = CATEGORY_LABELS[0];
  renderBars(els.categoryStats, {}, { keys: CATEGORY_LABELS });
  renderBars(els.severityStats, {}, {
    keys: ["紧急", "普通", "不急"],
    classOf: (label) => `severity-${SEVERITY_CLASS[label] || "normal"}`,
  });
  await loadExamples();
  await refreshAll();
  els.description.focus();
}

init();
