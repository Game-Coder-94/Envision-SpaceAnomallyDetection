const state = {
  channels: [],
  selected: null,
  offset: 0,
  detail: null,
  searchTimer: null,
  toastTimer: null,
};

const elements = {
  channelList: document.querySelector("#channel-list"),
  channelSearch: document.querySelector("#channel-search"),
  trainedFilter: document.querySelector("#trained-filter"),
  chart: document.querySelector("#signal-chart"),
  chartEmpty: document.querySelector("#chart-empty"),
  range: document.querySelector("#range-select"),
  rows: document.querySelector("#dataset-rows"),
  previous: document.querySelector("#previous-page"),
  next: document.querySelector("#next-page"),
  predict: document.querySelector("#run-inference"),
  toast: document.querySelector("#toast"),
};

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || `Request failed (${response.status})`);
  }
  return payload;
}

function showError(message) {
  elements.toast.textContent = message;
  elements.toast.classList.add("visible");
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => elements.toast.classList.remove("visible"), 4200);
}

function formatNumber(value) {
  return new Intl.NumberFormat("en-US").format(value);
}

function formatTimestamp(value, options = {}) {
  if (!value) return "-";
  const date = new Date(value);
  return new Intl.DateTimeFormat("en-GB", {
    timeZone: "UTC",
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    ...options,
  }).format(date);
}

function renderChannels(channels) {
  state.channels = channels;
  document.querySelector("#channel-count").textContent = channels.length;
  const mobileSelect = document.querySelector("#mobile-channel-select");
  mobileSelect.innerHTML = '<option value="">Choose channel...</option>' + channels.map((channel) =>
    `<option value="${channel.name}">${channel.name}${channel.trained ? " (model)" : ""}</option>`
  ).join("");
  mobileSelect.value = channels.some((channel) => channel.name === state.selected)
    ? state.selected
    : "";
  if (!channels.length) {
    elements.channelList.innerHTML = '<div class="list-empty">No channels match this search.</div>';
    return;
  }
  elements.channelList.innerHTML = channels.map((channel) => `
    <button class="channel-item${channel.trained ? " trained" : ""}${channel.name === state.selected ? " selected" : ""}" data-channel="${channel.name}">
      <span class="channel-dot"></span>
      <span class="channel-name">${channel.name}</span>
      ${channel.trained ? '<span class="channel-badge">MODEL</span>' : ""}
    </button>
  `).join("");
}

async function loadChannels() {
  const params = new URLSearchParams();
  const search = elements.channelSearch.value.trim();
  if (search) params.set("search", search);
  if (elements.trainedFilter.checked) params.set("trained", "true");
  const payload = await requestJson(`/api/channels?${params}`);
  renderChannels(payload.channels);
}

async function loadOverview() {
  const overview = await requestJson("/api/overview");
  document.querySelector("#metric-channels").textContent = formatNumber(overview.channels);
  document.querySelector("#metric-models").textContent = formatNumber(overview.models);
  document.querySelector("#metric-labels").textContent = formatNumber(overview.labelIntervals);
  const coverage = overview.channels
    ? (overview.models / overview.channels) * 100
    : 0;
  document.querySelector("#metric-coverage").textContent = coverage.toFixed(1);
  document.querySelector("#coverage-copy").textContent = `${overview.models} channels have a trained model`;
}

function setLoadingChannel(channel) {
  state.selected = channel;
  state.offset = 0;
  state.detail = null;
  renderChannels(state.channels);
  document.querySelector("#selected-channel-title").textContent = channel;
  document.querySelector("#selected-channel-subtitle").textContent = "Loading channel metadata and telemetry samples...";
  document.querySelector("#chart-caption").textContent = "Loading telemetry history...";
  document.querySelector("#chart-point-count").textContent = "LOADING DATA";
  document.querySelector("#selected-channel-title").classList.add("mono");
  document.querySelector("#model-status").textContent = "LOADING";
  document.querySelector("#model-status").className = "status-chip neutral";
  document.querySelector("#score-value").textContent = "-";
  document.querySelector("#threshold-value").textContent = "-";
  document.querySelector("#inference-message").textContent = "Choose Run latest inference to score the most recent window.";
  document.querySelector("#inference-window").textContent = "MODEL RUNS ON DEMAND";
  document.querySelector("#score-ring").classList.remove("alert");
  elements.predict.disabled = true;
  elements.predict.classList.remove("busy");
  elements.rows.innerHTML = '<tr><td class="table-empty" colspan="3">Loading channel data...</td></tr>';
  document.querySelector("#label-list").innerHTML = '<div class="annotation-empty">Loading labeled intervals...</div>';
  elements.chartEmpty.hidden = false;
  elements.chartEmpty.querySelector("strong").textContent = "Loading signal...";
  elements.chartEmpty.querySelector("span:last-child").textContent = "Large telemetry files are read on demand";
  clearCanvas();
}

async function selectChannel(channel) {
  setLoadingChannel(channel);
  try {
    await loadChannelDetail();
  } catch (error) {
    showError(error.message);
    document.querySelector("#selected-channel-subtitle").textContent = "Could not load this channel.";
    document.querySelector("#chart-caption").textContent = "Channel data unavailable";
    elements.chartEmpty.querySelector("strong").textContent = "Unable to load signal";
    elements.chartEmpty.querySelector("span:last-child").textContent = error.message;
  }
}

async function loadChannelDetail() {
  if (!state.selected) return;
  const params = new URLSearchParams({
    offset: String(state.offset),
    range: elements.range.value,
  });
  const detail = await requestJson(`/api/channels/${encodeURIComponent(state.selected)}?${params}`);
  if (state.selected !== detail.name) return;
  state.detail = detail;
  renderChannelDetail(detail);
}

function renderChannelDetail(detail) {
  const meta = detail.metadata || {};
  const metaDescription = [
    meta.Subsystem && `Subsystem ${meta.Subsystem.replace("subsystem_", "")}`,
    meta["Physical Unit"] && meta["Physical Unit"].replaceAll("_", " "),
    meta.Group && `Group ${meta.Group}`,
  ].filter(Boolean).join(" | ");
  const labelCount = detail.labels.length;
  document.querySelector("#selected-channel-title").textContent = detail.name;
  document.querySelector("#selected-channel-subtitle").textContent =
    `${detail.trained ? "Trained model available" : "No trained model for this channel"}${metaDescription ? ` | ${metaDescription}` : ""} | ${formatNumber(detail.totalRows)} samples`;
  document.querySelector("#chart-caption").textContent =
    `90-second telemetry | ${elements.range.options[elements.range.selectedIndex].text}`;
  document.querySelector("#chart-point-count").textContent =
    `${formatNumber(detail.chartPoints.length)} DISPLAYED POINTS`;
  document.querySelector("#chart-date-range").textContent = detail.chartPoints.length
    ? `${formatTimestamp(detail.chartPoints[0].time, { year: undefined, month: "short", day: "2-digit" })} - ${formatTimestamp(detail.chartPoints.at(-1).time, { year: undefined, month: "short", day: "2-digit" })} UTC`
    : "NO VALID SAMPLES";
  document.querySelector("#model-status").textContent = detail.trained ? "MODEL READY" : "NO MODEL";
  document.querySelector("#model-status").className = `status-chip ${detail.trained ? "ready" : "neutral"}`;
  document.querySelector("#label-count").textContent = labelCount;
  elements.predict.disabled = !detail.trained;
  renderTable(detail);
  renderLabels(detail.labels);
  drawChart(detail.chartPoints, detail.labels);
}

function renderTable(detail) {
  const start = detail.totalRows ? detail.offset + 1 : 0;
  const end = Math.min(detail.offset + detail.rows.length, detail.totalRows);
  document.querySelector("#row-range").textContent =
    `${formatNumber(start)}-${formatNumber(end)} of ${formatNumber(detail.totalRows)} rows`;
  elements.previous.disabled = detail.offset === 0;
  elements.next.disabled = detail.offset + detail.pageSize >= detail.totalRows;
  if (!detail.rows.length) {
    elements.rows.innerHTML = '<tr><td class="table-empty" colspan="3">No records are available for this channel.</td></tr>';
    return;
  }
  elements.rows.innerHTML = detail.rows.map((row) => {
    const valid = row.value !== null && Number.isFinite(row.value);
    return `<tr>
      <td>${formatTimestamp(row.time)}</td>
      <td>${valid ? row.value.toPrecision(8) : "-"}</td>
      <td class="table-status${valid ? "" : " missing"}">${valid ? "VALID" : "MISSING"}</td>
    </tr>`;
  }).join("");
}

function renderLabels(labels) {
  const container = document.querySelector("#label-list");
  if (!labels.length) {
    container.innerHTML = '<div class="no-labels">No ground-truth intervals for this channel.</div>';
    return;
  }
  container.innerHTML = labels.map((label) => `
    <div class="label-item">
      <span class="label-stripe"></span>
      <div class="label-details">
        <span class="label-id">${label.id}</span>
        <span class="label-time">${formatTimestamp(label.start)} to ${formatTimestamp(label.end)}</span>
      </div>
    </div>
  `).join("");
}

function clearCanvas() {
  const context = elements.chart.getContext("2d");
  const ratio = window.devicePixelRatio || 1;
  const rect = elements.chart.getBoundingClientRect();
  elements.chart.width = Math.max(1, Math.floor(rect.width * ratio));
  elements.chart.height = Math.max(1, Math.floor(rect.height * ratio));
  context.clearRect(0, 0, elements.chart.width, elements.chart.height);
}

function drawChart(points, labels) {
  const canvas = elements.chart;
  const context = canvas.getContext("2d");
  const ratio = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(1, rect.width);
  const height = Math.max(1, rect.height);
  canvas.width = Math.floor(width * ratio);
  canvas.height = Math.floor(height * ratio);
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);

  const valid = points
    .map((point, index) => ({ ...point, index, stamp: new Date(point.time).getTime() }))
    .filter((point) => point.value !== null && Number.isFinite(point.value));
  elements.chartEmpty.hidden = valid.length > 1;
  if (valid.length < 2) return;

  let min = Math.min(...valid.map((point) => point.value));
  let max = Math.max(...valid.map((point) => point.value));
  if (min === max) { min -= 1; max += 1; }
  const padTop = 13;
  const padBottom = 24;
  const padLeft = 47;
  const padRight = 10;
  const plotWidth = width - padLeft - padRight;
  const plotHeight = height - padTop - padBottom;
  const valueSpan = max - min;
  const timeStart = new Date(points[0].time).getTime();
  const timeEnd = new Date(points.at(-1).time).getTime();
  const xForTime = (time) => padLeft + ((time - timeStart) / Math.max(1, timeEnd - timeStart)) * plotWidth;
  const yForValue = (value) => padTop + ((max - value) / valueSpan) * plotHeight;

  context.font = '8px "DM Mono", monospace';
  context.textAlign = "right";
  context.textBaseline = "middle";
  for (let line = 0; line <= 4; line += 1) {
    const y = padTop + (plotHeight * line) / 4;
    const value = max - (valueSpan * line) / 4;
    context.beginPath();
    context.moveTo(padLeft, y);
    context.lineTo(width - padRight, y);
    context.strokeStyle = "#2a332c";
    context.lineWidth = 1;
    context.stroke();
    context.fillStyle = "#77837a";
    context.fillText(Number(value.toPrecision(4)).toString(), padLeft - 8, y);
  }

  const visibleLabels = labels
    .map((label) => ({ start: new Date(label.start).getTime(), end: new Date(label.end).getTime() }))
    .filter((label) => Number.isFinite(label.start) && Number.isFinite(label.end))
    .filter((label) => label.end >= timeStart && label.start <= timeEnd);
  visibleLabels.forEach((label) => {
    const startX = Math.max(padLeft, xForTime(label.start));
    const endX = Math.min(width - padRight, xForTime(label.end));
    context.fillStyle = "rgba(227, 133, 104, .13)";
    context.fillRect(startX, padTop, Math.max(2, endX - startX), plotHeight);
  });

  context.beginPath();
  context.strokeStyle = "#b8ec79";
  context.lineWidth = 1.6;
  context.lineJoin = "round";
  context.lineCap = "round";
  valid.forEach((point, index) => {
    const x = padLeft + (point.index / Math.max(1, points.length - 1)) * plotWidth;
    const y = yForValue(point.value);
    if (index === 0 || point.index - valid[index - 1].index > 1) context.moveTo(x, y);
    else context.lineTo(x, y);
  });
  context.stroke();

  const gradient = context.createLinearGradient(0, padTop, 0, padTop + plotHeight);
  gradient.addColorStop(0, "rgba(180, 241, 108, .13)");
  gradient.addColorStop(1, "rgba(180, 241, 108, 0)");
  context.lineTo(width - padRight, padTop + plotHeight);
  context.lineTo(padLeft, padTop + plotHeight);
  context.closePath();
  context.fillStyle = gradient;
  context.fill();

  const first = new Date(points[0].time);
  const last = new Date(points.at(-1).time);
  context.fillStyle = "#77837a";
  context.textAlign = "left";
  context.textBaseline = "alphabetic";
  context.fillText(formatTimestamp(first.toISOString(), { year: undefined, month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit" }), padLeft, height - 5);
  context.textAlign = "right";
  context.fillText(formatTimestamp(last.toISOString(), { year: undefined, month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit" }), width - padRight, height - 5);
}

async function runInference() {
  if (!state.selected || elements.predict.disabled) return;
  elements.predict.disabled = true;
  elements.predict.classList.add("busy");
  elements.predict.querySelector("span:first-child").textContent = "Scoring latest window...";
  document.querySelector("#inference-message").textContent = "The channel-specific LSTM is evaluating 64 recent samples.";
  try {
    const result = await requestJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ channel: state.selected }),
    });
    if (result.channel !== state.selected) return;
    const score = result.probability;
    const threshold = result.threshold;
    const alert = result.anomaly;
    document.querySelector("#score-value").textContent = `${(score * 100).toFixed(1)}%`;
    document.querySelector("#threshold-value").textContent = threshold.toFixed(4);
    document.querySelector("#model-status").textContent = alert ? "ANOMALY FLAG" : "WITHIN RANGE";
    document.querySelector("#model-status").className = `status-chip ${alert ? "alert" : "ready"}`;
    document.querySelector("#score-ring").classList.toggle("alert", alert);
    document.querySelector("#inference-message").textContent = alert
      ? "Latest window exceeds this channel's calibrated threshold."
      : "Latest window is below this channel's calibrated threshold.";
    document.querySelector("#inference-window").textContent =
      `${formatTimestamp(result.windowStart)} - ${formatTimestamp(result.windowEnd)} UTC`;
    document.querySelector("#threshold-marker").style.left = `${Math.max(1, Math.min(99, threshold * 100))}%`;
  } catch (error) {
    showError(error.message);
    document.querySelector("#inference-message").textContent = error.message;
  } finally {
    elements.predict.disabled = !state.detail?.trained;
    elements.predict.classList.remove("busy");
    elements.predict.querySelector("span:first-child").textContent = "Run latest inference";
  }
}

function updateView(view) {
  document.querySelectorAll(".nav-item").forEach((item) => {
    item.classList.toggle("active", item.dataset.view === view);
  });
  const headings = {
    overview: ["Overview", "See beyond the signal.", "Explore spacecraft telemetry and surface unusual behavior with channel-specific LSTM models."],
    dataset: ["Dataset explorer", "Explore every signal.", "Browse channel telemetry, ground-truth intervals, and individual observations."],
    models: ["Model registry", "Models, by channel.", "Run saved channel-specific LSTM classifiers against the latest telemetry window."],
  };
  const [breadcrumb, title, description] = headings[view] || headings.overview;
  document.querySelector("#breadcrumb").textContent = breadcrumb;
  document.querySelector("#page-title").innerHTML = `${title.slice(0, -1)}<span class="title-period">.</span>`;
  document.querySelector("#page-description").textContent = description;
  elements.trainedFilter.checked = view === "models";
  loadChannels().catch((error) => showError(error.message));
}

document.querySelectorAll(".nav-item").forEach((item) => {
  item.addEventListener("click", () => updateView(item.dataset.view));
});

elements.channelList.addEventListener("click", (event) => {
  const button = event.target.closest("[data-channel]");
  if (button) selectChannel(button.dataset.channel);
});

document.querySelector("#mobile-channel-select").addEventListener("change", (event) => {
  if (event.target.value) selectChannel(event.target.value);
});

elements.channelSearch.addEventListener("input", () => {
  clearTimeout(state.searchTimer);
  state.searchTimer = setTimeout(() => loadChannels().catch((error) => showError(error.message)), 150);
});

elements.trainedFilter.addEventListener("change", () => {
  loadChannels().catch((error) => showError(error.message));
});

elements.range.addEventListener("change", () => {
  if (state.selected) loadChannelDetail().catch((error) => showError(error.message));
});

elements.previous.addEventListener("click", () => {
  state.offset = Math.max(0, state.offset - (state.detail?.pageSize || 25));
  loadChannelDetail().catch((error) => showError(error.message));
});

elements.next.addEventListener("click", () => {
  state.offset += state.detail?.pageSize || 25;
  loadChannelDetail().catch((error) => showError(error.message));
});

elements.predict.addEventListener("click", runInference);

document.querySelector("#help-button").addEventListener("click", () => {
  showError("Select a channel to inspect its time series, labels, and available model inference.");
});

document.addEventListener("keydown", (event) => {
  if (event.key === "/" && !["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) {
    event.preventDefault();
    elements.channelSearch.focus();
  }
});

window.addEventListener("resize", () => {
  if (state.detail) drawChart(state.detail.chartPoints, state.detail.labels);
  else clearCanvas();
});

async function initialize() {
  try {
    await Promise.all([loadOverview(), loadChannels()]);
    document.querySelector("#chart-empty").hidden = false;
  } catch (error) {
    showError(error.message);
  }
}

initialize();
