const state = {
  featuresOrder: [],
  featuresMeta: {},
  categoricalOrder: [],
  categoricalMeta: {},
  presets: [],
  cropsCatalog: [],
  eda: null,
  lastResult: null,
  selectedRecIndex: 0,
  selectedModel: "Random Forest",
  numCrops: 57,
};

const CATEGORY_COLORS = {
  "Cereal & Millet": "#16a34a",
  "Pulse & Legume": "#0284c7",
  Vegetable: "#f59e0b",
  "Gourd & Cucurbit": "#10b981",
  "Fruit & Melon": "#ec4899",
  "Root & Tuber": "#8b5cf6",
  Oilseed: "#ea580c",
  "Fiber & Cash Crop": "#64748b",
};

const el = {
  modelStatus: document.getElementById("model-status"),
  presetChips: document.getElementById("preset-chips"),
  featureControls: document.getElementById("feature-controls"),
  categoricalControls: document.getElementById("categorical-controls"),
  form: document.getElementById("recommend-form"),
  resetBtn: document.getElementById("reset-btn"),
  predictBtn: document.getElementById("predict-btn"),
  errorBanner: document.getElementById("error-banner"),
  statTopCrop: document.getElementById("stat-top-crop"),
  statConfidence: document.getElementById("stat-confidence"),
  statSoilHealth: document.getElementById("stat-soil-health"),
  statModelName: document.getElementById("stat-model-name"),
  recCards: document.getElementById("rec-cards"),
  radarSvg: document.getElementById("radar-svg"),
  radarCropLabel: document.getElementById("radar-crop-label"),
  fitCropLabel: document.getElementById("fit-crop-label"),
  paramFitList: document.getElementById("param-fit-list"),
  fertTargetLabel: document.getElementById("fert-target-label"),
  fertilizerGrid: document.getElementById("fertilizer-grid"),
  datasetSummary: document.getElementById("dataset-summary"),
  leaderboardBody: document.querySelector("#leaderboard-table tbody"),
  importanceBars: document.getElementById("importance-bars"),
  modelCompareSvg: document.getElementById("model-compare-svg"),
  confusionMatrixWrap: document.getElementById("confusion-matrix-wrap"),
  cmSubtitle: document.getElementById("cm-subtitle"),
  perCropGrid: document.getElementById("per-crop-grid"),
  cropSearch: document.getElementById("crop-search"),
  seasonFilter: document.getElementById("season-filter"),
  cropCatalogGrid: document.getElementById("crop-catalog-grid"),
  edaDatasetMeta: document.getElementById("eda-dataset-meta"),
  distFeatureSelect: document.getElementById("dist-feature-select"),
  histSvg: document.getElementById("hist-svg"),
  distStatsStrip: document.getElementById("dist-stats-strip"),
  corrHeatmap: document.getElementById("corr-heatmap"),
  scatterXSelect: document.getElementById("scatter-x-select"),
  scatterYSelect: document.getElementById("scatter-y-select"),
  scatterSvg: document.getElementById("scatter-svg"),
  scatterTooltip: document.getElementById("scatter-tooltip"),
  scatterLegend: document.getElementById("scatter-legend"),
  categoryBars: document.getElementById("category-bars"),
  reportFiguresGrid: document.getElementById("report-figures-grid"),
};

function setupTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      buttons.forEach((b) => b.classList.toggle("active", b === btn));
      panels.forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
    });
  });
}

function buildFeatureControls() {
  el.featureControls.innerHTML = "";
  for (const name of state.featuresOrder) {
    const meta = state.featuresMeta[name];
    const row = document.createElement("div");
    row.className = "feature-item";
    row.innerHTML = `
      <div class="feature-top">
        <label for="num-${name}">${meta.label}</label>
        <div class="num-wrap">
          <input
            type="number"
            id="num-${name}"
            name="${name}"
            min="${meta.min}"
            max="${meta.max}"
            step="${meta.step}"
            value="${meta.default}"
            required
          />
          <span class="unit-tag">${meta.unit}</span>
        </div>
      </div>
      <input
        type="range"
        id="range-${name}"
        min="${meta.min}"
        max="${meta.max}"
        step="${meta.step}"
        value="${meta.default}"
        aria-label="${meta.label} slider"
      />
    `;
    const numInput = row.querySelector(`#num-${name}`);
    const rangeInput = row.querySelector(`#range-${name}`);

    rangeInput.addEventListener("input", () => {
      numInput.value = rangeInput.value;
      clearActivePreset();
    });
    numInput.addEventListener("input", () => {
      const val = parseFloat(numInput.value);
      if (!Number.isNaN(val)) {
        rangeInput.value = Math.min(meta.max, Math.max(meta.min, val));
      }
      clearActivePreset();
    });

    el.featureControls.appendChild(row);
  }

  el.categoricalControls.innerHTML = "";
  for (const col of state.categoricalOrder) {
    const meta = state.categoricalMeta[col];
    const wrap = document.createElement("div");
    wrap.className = "cat-field";
    const opts = meta.options
      .map(
        (opt) =>
          `<option value="${opt}" ${opt === meta.default ? "selected" : ""}>${opt}</option>`
      )
      .join("");
    wrap.innerHTML = `
      <label for="cat-${col}">${meta.label}</label>
      <select id="cat-${col}" name="${col}">${opts}</select>
    `;
    wrap.querySelector("select").addEventListener("change", clearActivePreset);
    el.categoricalControls.appendChild(wrap);
  }
}

function setFormValues(values) {
  for (const name of state.featuresOrder) {
    const val = values[name] ?? state.featuresMeta[name].default;
    const numInput = document.getElementById(`num-${name}`);
    const rangeInput = document.getElementById(`range-${name}`);
    if (numInput && rangeInput) {
      numInput.value = val;
      rangeInput.value = val;
    }
  }
  for (const col of state.categoricalOrder) {
    const sel = document.getElementById(`cat-${col}`);
    if (sel) {
      sel.value = values[col] ?? state.categoricalMeta[col].default;
    }
  }
}

function clearActivePreset() {
  document.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("active"));
}

function buildPresets() {
  el.presetChips.innerHTML = "";
  state.presets.forEach((preset, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-chip" + (idx === 0 ? " active" : "");
    btn.textContent = preset.name;
    btn.title = preset.region;
    btn.addEventListener("click", () => {
      clearActivePreset();
      btn.classList.add("active");
      setFormValues(preset.values);
      runRecommendation();
    });
    el.presetChips.appendChild(btn);
  });
}

function getFormPayload() {
  const payload = { top_k: 3, model_name: state.selectedModel };
  for (const name of state.featuresOrder) {
    payload[name] = parseFloat(document.getElementById(`num-${name}`).value);
  }
  for (const col of state.categoricalOrder) {
    payload[col] = document.getElementById(`cat-${col}`).value;
  }
  return payload;
}

function setupModelSwitcher() {
  const buttons = document.querySelectorAll(".model-btn");
  buttons.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.model === state.selectedModel);
    btn.addEventListener("click", () => {
      const model = btn.dataset.model;
      if (state.selectedModel === model) return;
      state.selectedModel = model;
      buttons.forEach((b) => b.classList.toggle("active", b === btn));
      el.modelStatus.innerHTML = `<span class="dot"></span><span>${state.selectedModel} • ${state.numCrops} Crops</span>`;
      runRecommendation();
    });
  });
}

function showError(msg) {
  if (!msg) {
    el.errorBanner.classList.add("hidden");
    el.errorBanner.textContent = "";
    return;
  }
  el.errorBanner.textContent = msg;
  el.errorBanner.classList.remove("hidden");
}

function drawRadarChart(radarData) {
  const cx = 180;
  const cy = 160;
  const radius = 104;
  const count = radarData.length;
  const svgParts = [];

  [0.25, 0.5, 0.75, 1.0].forEach((scale) => {
    const pts = [];
    for (let i = 0; i < count; i++) {
      const angle = (Math.PI * 2 * i) / count - Math.PI / 2;
      const r = radius * scale;
      pts.push(`${(cx + r * Math.cos(angle)).toFixed(1)},${(cy + r * Math.sin(angle)).toFixed(1)}`);
    }
    svgParts.push(
      `<polygon points="${pts.join(" ")}" fill="none" stroke="#dce6df" stroke-width="1" />`
    );
  });

  radarData.forEach((item, i) => {
    const angle = (Math.PI * 2 * i) / count - Math.PI / 2;
    const x2 = cx + radius * Math.cos(angle);
    const y2 = cy + radius * Math.sin(angle);
    svgParts.push(
      `<line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#dce6df" stroke-width="1" />`
    );

    const lx = cx + (radius + 24) * Math.cos(angle);
    const ly = cy + (radius + 18) * Math.sin(angle);
    const anchor = Math.cos(angle) > 0.25 ? "start" : Math.cos(angle) < -0.25 ? "end" : "middle";
    svgParts.push(
      `<text x="${lx.toFixed(1)}" y="${(ly + 4).toFixed(1)}" text-anchor="${anchor}" font-size="11" font-weight="600" fill="#334155">${item.label}</text>`
    );
  });

  const buildPolygon = (key, fill, stroke) => {
    const pts = radarData.map((item, i) => {
      const angle = (Math.PI * 2 * i) / count - Math.PI / 2;
      const r = radius * (Math.max(4, item[key]) / 100);
      return `${(cx + r * Math.cos(angle)).toFixed(1)},${(cy + r * Math.sin(angle)).toFixed(1)}`;
    });
    return `<polygon points="${pts.join(" ")}" fill="${fill}" stroke="${stroke}" stroke-width="2" />`;
  };

  svgParts.push(buildPolygon("optimal", "rgba(22, 163, 74, 0.20)", "#16a34a"));
  svgParts.push(buildPolygon("user", "rgba(2, 132, 199, 0.22)", "#0284c7"));

  el.radarSvg.innerHTML = svgParts.join("");
}

function renderSelectedCropDetails(rec) {
  el.radarCropLabel.textContent = rec.display_name;
  el.fitCropLabel.textContent = `${rec.display_name} (Avg Fit: ${rec.agronomic_fit}%)`;

  drawRadarChart(rec.radar_comparison);

  el.paramFitList.innerHTML = rec.parameter_fits
    .map(
      (p) => `
      <div class="fit-row">
        <span class="fit-label">${p.label.split(" (")[0]}</span>
        <div class="fit-bar-wrap">
          <div class="progress-track">
            <div class="progress-fill" style="width:${p.fit_score}%"></div>
          </div>
          <span class="fit-sub">Input: ${p.value} ${p.unit} | Ideal: ${p.min}–${p.max} ${p.unit}</span>
        </div>
        <span class="badge ${p.status}">${p.status}</span>
      </div>
    `
    )
    .join("");
}

function renderResults(data) {
  state.lastResult = data;
  state.selectedRecIndex = 0;

  const top = data.recommendations[0];
  el.statTopCrop.textContent = top.display_name;
  el.statConfidence.textContent = `${top.confidence}%`;
  el.statSoilHealth.textContent = `${data.soil_health_score} / 100`;
  el.statModelName.textContent = data.model_used;
  el.fertTargetLabel.textContent = `Tailored for ${top.display_name}`;

  el.recCards.innerHTML = "";
  data.recommendations.forEach((rec, idx) => {
    const card = document.createElement("div");
    card.className = "rec-card" + (idx === 0 ? " selected" : "");
    card.innerHTML = `
      <div class="rec-top">
        <div>
          <span class="rank-badge">#${rec.rank} Match</span>
          <h3>${rec.display_name}</h3>
          <span class="rec-category">${rec.category}</span>
        </div>
        <strong>${rec.confidence}%</strong>
      </div>
      <div class="progress-track">
        <div class="progress-fill" style="width:${Math.max(4, rec.confidence)}%"></div>
      </div>
      <div class="rec-meta">
        <span>${rec.season}</span>
        <span>${rec.water_need}</span>
        <span>Fit: ${rec.agronomic_fit}%</span>
      </div>
      <p class="rec-summary">${rec.summary}</p>
    `;
    card.addEventListener("click", () => {
      state.selectedRecIndex = idx;
      document.querySelectorAll(".rec-card").forEach((c, i) => c.classList.toggle("selected", i === idx));
      renderSelectedCropDetails(rec);
    });
    el.recCards.appendChild(card);
  });

  renderSelectedCropDetails(top);

  el.fertilizerGrid.innerHTML = data.fertilizer_advice
    .map(
      (item) => `
      <div class="fert-card">
        <div class="fert-head">
          <strong>${item.parameter}</strong>
          <span class="badge ${item.status}">${item.status}</span>
        </div>
        <p class="fert-summary">${item.summary}</p>
        <p class="fert-action">${item.action}</p>
      </div>
    `
    )
    .join("");
}

async function runRecommendation() {
  showError("");
  el.predictBtn.disabled = true;
  el.predictBtn.textContent = "Analyzing...";
  try {
    const res = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getFormPayload()),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail?.[0]?.msg || err.detail || "Invalid soil or climate input.");
    }
    const data = await res.json();
    renderResults(data);
  } catch (err) {
    showError(err.message || "Failed to fetch recommendation.");
  } finally {
    el.predictBtn.disabled = false;
    el.predictBtn.textContent = "Analyze & Recommend Crops";
  }
}

function drawModelCompareChart(leaderboard) {
  const W = 760;
  const H = 260;
  const pad = { top: 28, right: 20, bottom: 48, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const series = [
    { key: "cv_accuracy", label: "5-Fold CV", color: "#0ea5e9" },
    { key: "test_accuracy", label: "Test Acc", color: "#16a34a" },
    { key: "test_precision", label: "Precision", color: "#14b8a6" },
    { key: "test_f1", label: "Weighted F1", color: "#f59e0b" },
  ];

  const allVals = leaderboard.flatMap((r) => series.map((s) => r[s.key] ?? r.test_accuracy));
  const minY = Math.max(0, Math.floor((Math.min(...allVals) - 5) / 5) * 5);
  const maxY = 101;

  const parts = [];
  const step = Math.max(5, Math.round((100 - minY) / 4));
  for (let tick = minY; tick <= 100; tick += step) {
    const y = pad.top + plotH * (1 - (tick - minY) / (maxY - minY));
    parts.push(`<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3 3" />`);
    parts.push(`<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748b">${tick}%</text>`);
  }

  const groupW = plotW / leaderboard.length;
  const barW = Math.min(26, (groupW - 28) / series.length);

  leaderboard.forEach((row, gIdx) => {
    const gx = pad.left + gIdx * groupW + groupW / 2;
    const totalGroupW = series.length * barW + (series.length - 1) * 4;
    const startX = gx - totalGroupW / 2;

    series.forEach((s, sIdx) => {
      const val = row[s.key] ?? row.test_accuracy;
      const clamped = Math.max(minY, Math.min(100, val));
      const barH = plotH * ((clamped - minY) / (maxY - minY));
      const x = startX + sIdx * (barW + 4);
      const y = pad.top + plotH - barH;
      parts.push(
        `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW}" height="${barH.toFixed(1)}" rx="3" fill="${s.color}"><title>${row.model} — ${s.label}: ${val}%</title></rect>`
      );
    });

    parts.push(
      `<text x="${gx.toFixed(1)}" y="${H - 22}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">${row.model}</text>`
    );
  });

  series.forEach((s, idx) => {
    const lx = pad.left + idx * 125;
    parts.push(`<rect x="${lx}" y="6" width="11" height="11" rx="2" fill="${s.color}" />`);
    parts.push(`<text x="${lx + 16}" y="15" font-size="11" font-weight="600" fill="#334155">${s.label}</text>`);
  });

  el.modelCompareSvg.innerHTML = parts.join("");
}

function renderConfusionMatrix(cm, bestModel) {
  if (!cm || !cm.labels || !cm.matrix) return;
  const { labels, matrix } = cm;
  const maxVal = Math.max(1, ...matrix.flat());
  el.cmSubtitle.textContent = `${bestModel} • ${labels.length}×${labels.length} Holdout Matrix`;

  let html = '<table class="cm-table"><thead><tr><th>True \\ Pred</th>';
  labels.forEach((lbl) => {
    html += `<th class="cm-col-head">${lbl}</th>`;
  });
  html += "</tr></thead><tbody>";

  matrix.forEach((row, i) => {
    html += `<tr><th>${labels[i]}</th>`;
    row.forEach((val, j) => {
      const intensity = val / maxVal;
      const bg =
        val === 0
          ? "#ffffff"
          : i === j
          ? `rgba(22, 163, 74, ${(0.25 + 0.75 * intensity).toFixed(2)})`
          : `rgba(220, 38, 38, ${(0.25 + 0.65 * intensity).toFixed(2)})`;
      const color = intensity > 0.55 ? "#ffffff" : "#15251c";
      html += `<td style="background:${bg};color:${color};font-weight:${val > 0 ? 700 : 400}" title="True: ${labels[i]} | Pred: ${labels[j]} | Count: ${val}">${val || ""}</td>`;
    });
    html += "</tr>";
  });

  html += "</tbody></table>";
  el.confusionMatrixWrap.innerHTML = html;
}

function renderAnalytics(metrics) {
  el.datasetSummary.textContent = `${metrics.dataset.total_samples.toLocaleString()} samples • ${metrics.dataset.num_crops} crops • 80/20 holdout`;

  el.leaderboardBody.innerHTML = metrics.leaderboard
    .map((row) => {
      const isWinner = row.model === metrics.best_model;
      return `
        <tr>
          <td><strong>${row.model}</strong></td>
          <td>${row.cv_accuracy}% <span class="hint">(±${row.cv_std}%)</span></td>
          <td>${row.test_accuracy}%</td>
          <td>${row.test_precision ?? row.test_accuracy}%</td>
          <td>${row.test_recall ?? row.test_accuracy}%</td>
          <td>${row.test_f1}%</td>
          <td>${isWinner ? '<span class="badge optimal">Best</span>' : '<span class="hint">Evaluated</span>'}</td>
        </tr>
      `;
    })
    .join("");

  const maxImp = Math.max(1, ...metrics.feature_importances.map((i) => i.importance));
  el.importanceBars.innerHTML = metrics.feature_importances
    .map(
      (item) => `
      <div class="imp-row">
        <div class="imp-top">
          <span>${item.label}</span>
          <span>${item.importance}%</span>
        </div>
        <div class="progress-track">
          <div class="progress-fill" style="width:${(item.importance / maxImp) * 100}%"></div>
        </div>
      </div>
    `
    )
    .join("");

  drawModelCompareChart(metrics.leaderboard);
  renderConfusionMatrix(metrics.confusion_matrix, metrics.best_model);

  const entries = Object.entries(metrics.per_crop_f1).sort((a, b) => a[0].localeCompare(b[0]));
  el.perCropGrid.innerHTML = entries
    .map(
      ([crop, score]) => `
      <div class="crop-score-tile">
        <span>${crop}</span>
        <span class="badge optimal">${score}%</span>
      </div>
    `
    )
    .join("");
}

function drawHistogram(feature) {
  const eda = state.eda;
  if (!eda) return;
  const hist = eda.histograms[feature];
  const stats = eda.feature_stats[feature];

  const W = 540;
  const H = 250;
  const pad = { top: 20, right: 16, bottom: 38, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const counts = hist.counts;
  const edges = hist.edges;
  const maxC = Math.max(1, ...counts);
  const barW = plotW / counts.length;

  const parts = [];
  for (let i = 0; i <= 4; i++) {
    const val = Math.round((maxC * i) / 4);
    const y = pad.top + plotH * (1 - i / 4);
    parts.push(`<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3 3" />`);
    parts.push(`<text x="${pad.left - 6}" y="${y + 4}" text-anchor="end" font-size="10" fill="#64748b">${val}</text>`);
  }

  counts.forEach((c, idx) => {
    const h = plotH * (c / maxC);
    const x = pad.left + idx * barW + 2;
    const y = pad.top + plotH - h;
    parts.push(
      `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(4, barW - 4).toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="#0284c7" opacity="0.85"><title>${edges[idx]} – ${edges[idx + 1]} ${stats.unit}: ${c} samples</title></rect>`
    );
    if (idx % 2 === 0) {
      parts.push(
        `<text x="${(x + barW / 2).toFixed(1)}" y="${H - 16}" text-anchor="middle" font-size="10" fill="#64748b">${edges[idx]}</text>`
      );
    }
  });

  const minEdge = edges[0];
  const maxEdge = edges[edges.length - 1];
  const meanX = pad.left + plotW * ((stats.mean - minEdge) / Math.max(1e-6, maxEdge - minEdge));
  parts.push(`<line x1="${meanX.toFixed(1)}" y1="${pad.top}" x2="${meanX.toFixed(1)}" y2="${pad.top + plotH}" stroke="#dc2626" stroke-width="2" stroke-dasharray="4 3" />`);
  parts.push(`<text x="${Math.min(W - 70, meanX + 4).toFixed(1)}" y="${pad.top + 12}" font-size="10" font-weight="700" fill="#dc2626">Mean ${stats.mean}</text>`);

  el.histSvg.innerHTML = parts.join("");

  el.distStatsStrip.innerHTML = `
    <div class="dist-stat-pill"><span>Min</span><strong>${stats.min} ${stats.unit}</strong></div>
    <div class="dist-stat-pill"><span>Mean</span><strong>${stats.mean} ${stats.unit}</strong></div>
    <div class="dist-stat-pill"><span>Median</span><strong>${stats.median} ${stats.unit}</strong></div>
    <div class="dist-stat-pill"><span>Max</span><strong>${stats.max} ${stats.unit}</strong></div>
    <div class="dist-stat-pill"><span>Std Dev</span><strong>${stats.std}</strong></div>
  `;
}

function renderCorrelationHeatmap(corr) {
  const { labels, matrix } = corr;
  let html = '<table class="corr-table"><thead><tr><th></th>';
  labels.forEach((lbl) => {
    html += `<th>${lbl}</th>`;
  });
  html += "</tr></thead><tbody>";

  matrix.forEach((row, i) => {
    html += `<tr><th>${labels[i]}</th>`;
    row.forEach((val) => {
      const absV = Math.abs(val);
      const bg =
        val >= 0
          ? `rgba(22, 163, 74, ${(0.08 + absV * 0.72).toFixed(2)})`
          : `rgba(239, 68, 68, ${(0.08 + absV * 0.72).toFixed(2)})`;
      const color = absV > 0.55 ? "#ffffff" : "#15251c";
      html += `<td style="background:${bg};color:${color}">${val.toFixed(2)}</td>`;
    });
    html += "</tr>";
  });

  html += "</tbody></table>";
  el.corrHeatmap.innerHTML = html;
}

function drawScatterPlot() {
  const eda = state.eda;
  if (!eda) return;
  const xKey = el.scatterXSelect.value;
  const yKey = el.scatterYSelect.value;
  const pts = eda.scatter_points;

  const W = 680;
  const H = 340;
  const pad = { top: 18, right: 20, bottom: 44, left: 54 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const xs = pts.map((p) => p[xKey]);
  const ys = pts.map((p) => p[yKey]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);

  const scaleX = (v) => pad.left + plotW * ((v - minX) / Math.max(1e-6, maxX - minX));
  const scaleY = (v) => pad.top + plotH * (1 - (v - minY) / Math.max(1e-6, maxY - minY));

  const parts = [];
  for (let i = 0; i <= 4; i++) {
    const xv = minX + ((maxX - minX) * i) / 4;
    const yv = minY + ((maxY - minY) * i) / 4;
    const px = scaleX(xv);
    const py = scaleY(yv);
    parts.push(`<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${W - pad.right}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="3 3" />`);
    parts.push(`<line x1="${px.toFixed(1)}" y1="${pad.top}" x2="${px.toFixed(1)}" y2="${pad.top + plotH}" stroke="#e2e8f0" stroke-dasharray="3 3" />`);
    parts.push(`<text x="${pad.left - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#64748b">${yv.toFixed(0)}</text>`);
    parts.push(`<text x="${px.toFixed(1)}" y="${H - 22}" text-anchor="middle" font-size="10" fill="#64748b">${xv.toFixed(0)}</text>`);
  }

  parts.push(
    `<text x="${pad.left + plotW / 2}" y="${H - 5}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">${state.featuresMeta[xKey].label} (${state.featuresMeta[xKey].unit})</text>`
  );
  parts.push(
    `<text x="14" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155" transform="rotate(-90 14 ${pad.top + plotH / 2})">${state.featuresMeta[yKey].label} (${state.featuresMeta[yKey].unit})</text>`
  );

  pts.forEach((p, idx) => {
    const cx = scaleX(p[xKey]).toFixed(1);
    const cy = scaleY(p[yKey]).toFixed(1);
    const color = CATEGORY_COLORS[p.category] || "#16a34a";
    parts.push(
      `<circle class="scatter-pt" data-idx="${idx}" cx="${cx}" cy="${cy}" r="4.0" fill="${color}" fill-opacity="0.78" stroke="#ffffff" stroke-width="0.7" />`
    );
  });

  el.scatterSvg.innerHTML = parts.join("");

  el.scatterSvg.querySelectorAll(".scatter-pt").forEach((circle) => {
    circle.addEventListener("mouseenter", (evt) => {
      const p = pts[parseInt(circle.dataset.idx, 10)];
      el.scatterTooltip.innerHTML = `<strong>${p.display_name}</strong> (${p.category})<br/>${xKey}: ${p[xKey]} | ${yKey}: ${p[yKey]}`;
      el.scatterTooltip.classList.remove("hidden");
      const rect = el.scatterSvg.getBoundingClientRect();
      el.scatterTooltip.style.left = `${evt.clientX - rect.left + 12}px`;
      el.scatterTooltip.style.top = `${Math.max(4, evt.clientY - rect.top - 32)}px`;
    });
    circle.addEventListener("mouseleave", () => {
      el.scatterTooltip.classList.add("hidden");
    });
  });
}

function renderEDA(eda, figuresData) {
  state.eda = eda;
  el.edaDatasetMeta.textContent = `${eda.total_samples.toLocaleString()} samples across ${eda.num_crops} crops`;

  const optionsHtml = state.featuresOrder
    .map((f) => `<option value="${f}">${state.featuresMeta[f].label}</option>`)
    .join("");
  el.distFeatureSelect.innerHTML = optionsHtml;
  el.scatterXSelect.innerHTML = optionsHtml;
  el.scatterYSelect.innerHTML = optionsHtml;

  el.distFeatureSelect.value = state.featuresOrder.includes("N") ? "N" : state.featuresOrder[0];
  el.scatterXSelect.value = state.featuresOrder.includes("TEMP") ? "TEMP" : state.featuresOrder[0];
  el.scatterYSelect.value = state.featuresOrder.includes("RELATIVE_HUMIDITY")
    ? "RELATIVE_HUMIDITY"
    : state.featuresOrder[1];

  el.distFeatureSelect.addEventListener("change", () => drawHistogram(el.distFeatureSelect.value));
  el.scatterXSelect.addEventListener("change", drawScatterPlot);
  el.scatterYSelect.addEventListener("change", drawScatterPlot);

  drawHistogram(el.distFeatureSelect.value);
  renderCorrelationHeatmap(eda.correlation_matrix);
  drawScatterPlot();

  el.scatterLegend.innerHTML = Object.entries(CATEGORY_COLORS)
    .map(
      ([cat, color]) => `
      <div class="scatter-legend-item">
        <span class="scatter-dot-swatch" style="background:${color}"></span>
        <span>${cat}</span>
      </div>
    `
    )
    .join("");

  const maxCat = Math.max(1, ...eda.category_counts.map((c) => c.samples));
  el.categoryBars.innerHTML = eda.category_counts
    .map(
      (c) => `
      <div class="cat-bar-row">
        <div class="cat-bar-top">
          <span>${c.category}</span>
          <span>${c.samples.toLocaleString()}</span>
        </div>
        <div class="progress-track">
          <div class="progress-fill" style="width:${(c.samples / maxCat) * 100}%;background:${CATEGORY_COLORS[c.category] || "#16a34a"}"></div>
        </div>
      </div>
    `
    )
    .join("");

  if (figuresData && figuresData.figures) {
    el.reportFiguresGrid.innerHTML = figuresData.figures
      .map(
        (fig) => `
        <div class="figure-card">
          <img src="${fig.url}" alt="${fig.title}" loading="lazy" />
          <div class="figure-card-foot">
            <span>${fig.title}</span>
            <a href="${fig.url}" download="${fig.name}">Download PNG</a>
          </div>
        </div>
      `
      )
      .join("");
  }
}

function renderCatalog() {
  const q = el.cropSearch.value.trim().toLowerCase();
  const season = el.seasonFilter.value.toLowerCase();

  const filtered = state.cropsCatalog.filter((crop) => {
    const matchesText =
      !q ||
      crop.display_name.toLowerCase().includes(q) ||
      crop.category.toLowerCase().includes(q) ||
      crop.soil_type.toLowerCase().includes(q);
    const matchesSeason = !season || crop.season.toLowerCase().includes(season);
    return matchesText && matchesSeason;
  });

  el.cropCatalogGrid.innerHTML = filtered
    .map((crop) => {
      const r = crop.ranges;
      return `
        <div class="catalog-card">
          <div class="rec-top">
            <div>
              <h3>${crop.display_name}</h3>
              <span class="rec-category">${crop.category} • ${crop.season}</span>
            </div>
            <span class="badge optimal">${crop.water_need}</span>
          </div>
          <p class="rec-summary">${crop.summary}</p>
          <div class="catalog-ranges">
            <span>N: ${r.N[0]}–${r.N[2]} kg/ha</span>
            <span>P: ${r.P[0]}–${r.P[2]} kg/ha</span>
            <span>K: ${r.K[0]}–${r.K[2]} kg/ha</span>
            <span>pH: ${r.SOIL_PH[0]}–${r.SOIL_PH[2]}</span>
            <span>Temp: ${r.TEMP[0]}–${r.TEMP[2]} °C</span>
            <span>RH: ${r.RELATIVE_HUMIDITY[0]}–${r.RELATIVE_HUMIDITY[2]} %</span>
          </div>
        </div>
      `;
    })
    .join("");
}

async function init() {
  setupTabs();

  const [healthRes, featRes, presetRes, metricsRes, cropsRes, edaRes, figRes] = await Promise.all([
    fetch("/api/health"),
    fetch("/api/features"),
    fetch("/api/presets"),
    fetch("/api/metrics"),
    fetch("/api/crops"),
    fetch("/api/eda"),
    fetch("/api/figures"),
  ]);

  const health = await healthRes.json();
  state.selectedModel = health.model;
  state.numCrops = health.num_crops;
  el.modelStatus.innerHTML = `<span class="dot"></span><span>${health.model} • ${health.num_crops} Crops</span>`;
  setupModelSwitcher();

  const featData = await featRes.json();
  state.featuresOrder = featData.order;
  state.featuresMeta = featData.features;
  state.categoricalOrder = featData.categorical_order || [];
  state.categoricalMeta = featData.categorical || {};
  buildFeatureControls();

  const presetData = await presetRes.json();
  state.presets = presetData.presets;
  buildPresets();

  if (state.presets.length > 0) {
    setFormValues(state.presets[0].values);
  }

  const metrics = await metricsRes.json();
  renderAnalytics(metrics);

  const cropsData = await cropsRes.json();
  state.cropsCatalog = cropsData.crops;
  renderCatalog();

  const [edaData, figData] = await Promise.all([edaRes.json(), figRes.json()]);
  renderEDA(edaData, figData);

  el.form.addEventListener("submit", (e) => {
    e.preventDefault();
    runRecommendation();
  });

  el.resetBtn.addEventListener("click", () => {
    clearActivePreset();
    const defaults = {};
    for (const name of state.featuresOrder) {
      defaults[name] = state.featuresMeta[name].default;
    }
    for (const col of state.categoricalOrder) {
      defaults[col] = state.categoricalMeta[col].default;
    }
    setFormValues(defaults);
    runRecommendation();
  });

  el.cropSearch.addEventListener("input", renderCatalog);
  el.seasonFilter.addEventListener("change", renderCatalog);

  await runRecommendation();
}

init().catch((err) => {
  showError("Failed to initialize application: " + err.message);
});
