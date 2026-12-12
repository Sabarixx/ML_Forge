/**
 * Interactive MLForge workspace logic:
 *   - Profile hydration and session management
 *   - Drag-and-drop CSV uploads with client-side validation
 *   - Dataset inspection preview and dynamic target-column dropdown
 *   - Multi-algorithm classification/regression benchmarking via Chart.js
 *   - Experiment history reloading and live single-row predictions
 *
 * All dynamic text renders via DOM creation + textContent (no raw HTML injection).
 */

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const state = {
    datasets: [],
    selectedDatasetId: null,
    selectedPreview: null,
    experiments: [],
    activeExperiment: null,
    pendingFile: null,
    chartInstance: null,
};

if (!localStorage.getItem("token")) {
    window.location.href = "index.html";
}

function el(tag, className = "", text = null) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== null && text !== undefined) node.textContent = String(text);
    return node;
}

function setStatus(elementId, message, tone = "info") {
    const node = document.getElementById(elementId);
    if (!node) return;
    node.textContent = message;
    node.className = `status-msg is-${tone}`;
}

function wireInlineDelete(button, onConfirmed) {
    let resetTimer = null;
    button.addEventListener("click", async (e) => {
        e.stopPropagation();
        if (button.dataset.armed !== "true") {
            button.dataset.armed = "true";
            button.textContent = "Confirm?";
            resetTimer = window.setTimeout(() => {
                button.dataset.armed = "false";
                button.textContent = "Delete";
            }, 3000);
            return;
        }
        window.clearTimeout(resetTimer);
        button.disabled = true;
        button.textContent = "...";
        await onConfirmed();
    });
}

// ===== HEADER & SESSION =====
function initHeader() {
    const envPill = document.getElementById("apiEnvPill");
    if (envPill) {
        envPill.textContent = API_BASE.includes("127.0.0.1") ? "Local API" : "Live API";
        envPill.title = `Connected to ${API_BASE}`;
    }

    document.getElementById("logoutBtn").addEventListener("click", () => {
        localStorage.removeItem("token");
        window.location.href = "index.html";
    });

    apiRequest("/auth/me", "GET", null, true)
        .then((user) => {
            document.getElementById("userEmailPill").textContent = user.email;
        })
        .catch(() => {
            document.getElementById("userEmailPill").textContent = "Workspace";
        });
}

// ===== DATASETS & SCHEMA PREVIEW =====
async function loadDatasets(autoSelectId = null) {
    try {
        state.datasets = await apiRequest("/datasets/", "GET", null, true);
        renderDatasetList();
        renderDatasetDropdown();

        const targetId = autoSelectId || state.selectedDatasetId || (state.datasets[0]?.id ?? null);
        if (targetId && state.datasets.some((d) => d.id === targetId)) {
            await selectDataset(targetId);
        } else {
            document.getElementById("previewCard").hidden = true;
            resetTargetDropdown();
        }
    } catch (err) {
        setStatus("uploadMsg", err.message, "err");
    }
}

function resetTargetDropdown() {
    const targetSelect = document.getElementById("targetColumnInput");
    targetSelect.replaceChildren(el("option", "", "Select dataset first..."));
    targetSelect.value = "";
    targetSelect.disabled = true;
}

function renderDatasetList() {
    const listEl = document.getElementById("datasetList");
    document.getElementById("datasetCount").textContent = `${state.datasets.length} total`;

    if (state.datasets.length === 0) {
        listEl.replaceChildren(el("li", "empty-state", "No datasets uploaded yet"));
        return;
    }

    const fragment = document.createDocumentFragment();
    state.datasets.forEach((ds) => {
        const li = el("li", `item-row${ds.id === state.selectedDatasetId ? " is-active" : ""}`);
        const main = el("div", "item-main");
        main.appendChild(el("div", "item-title", ds.original_filename || ds.filename));

        const shapeText =
            ds.row_count && ds.column_count
                ? `${ds.row_count.toLocaleString()} rows · ${ds.column_count} cols`
                : `ID ${ds.id}`;
        const dateText = new Date(ds.upload_date).toLocaleDateString();
        main.appendChild(el("div", "item-meta", `${shapeText} · ${dateText}`));
        main.addEventListener("click", () => selectDataset(ds.id));

        const actions = el("div", "item-actions");
        const delBtn = el("button", "btn-inline danger", "Delete");
        delBtn.type = "button";
        wireInlineDelete(delBtn, () => deleteDataset(ds.id));
        actions.appendChild(delBtn);

        li.append(main, actions);
        fragment.appendChild(li);
    });
    listEl.replaceChildren(fragment);
}

function renderDatasetDropdown() {
    const select = document.getElementById("datasetIdInput");
    const options = [el("option", "", "Select a dataset...")];
    options[0].value = "";
    state.datasets.forEach((ds) => {
        const opt = el("option", "", `${ds.original_filename || ds.filename} (ID: ${ds.id})`);
        opt.value = String(ds.id);
        options.push(opt);
    });
    select.replaceChildren(...options);
    if (state.selectedDatasetId) {
        select.value = String(state.selectedDatasetId);
    }
}

async function selectDataset(datasetId) {
    if (!datasetId) {
        state.selectedDatasetId = null;
        state.selectedPreview = null;
        document.getElementById("previewCard").hidden = true;
        resetTargetDropdown();
        renderDatasetList();
        return;
    }

    state.selectedDatasetId = Number(datasetId);
    document.getElementById("datasetIdInput").value = String(state.selectedDatasetId);
    renderDatasetList();

    try {
        const preview = await apiRequest(`/datasets/${state.selectedDatasetId}/preview`, "GET", null, true);
        state.selectedPreview = preview;
        renderPreviewPanel(preview);
        populateTargetDropdown(preview);
    } catch (err) {
        document.getElementById("previewCard").hidden = true;
        resetTargetDropdown();
        setStatus("trainMsg", err.message, "err");
    }
}

function renderPreviewPanel(preview) {
    const card = document.getElementById("previewCard");
    card.hidden = false;

    const totalMissing = Object.values(preview.missing_values).reduce((sum, v) => sum + v, 0);
    document.getElementById("previewMeta").textContent =
        `${preview.original_filename} · ${preview.rows.toLocaleString()} rows × ${preview.columns.length} columns · ${totalMissing} missing cells`;

    const badges = preview.columns.map((col) => {
        const dtype = preview.dtypes[col] || "unknown";
        const missing = preview.missing_values[col] || 0;
        const suffix = missing > 0 ? ` · ${missing} null` : "";
        return el("span", "schema-chip", `${col}: ${dtype}${suffix}`);
    });
    document.getElementById("schemaBadges").replaceChildren(...badges);

    const table = document.getElementById("previewTable");
    const thead = table.querySelector("thead");
    const tbody = table.querySelector("tbody");

    const headRow = el("tr");
    preview.columns.forEach((col) => headRow.appendChild(el("th", "", col)));
    thead.replaceChildren(headRow);

    const bodyRows = preview.preview_rows.map((row) => {
        const tr = el("tr");
        preview.columns.forEach((col) => {
            const val = row[col];
            tr.appendChild(el("td", "", val === null || val === undefined ? "null" : String(val)));
        });
        return tr;
    });
    tbody.replaceChildren(...bodyRows);
}

function populateTargetDropdown(preview) {
    const select = document.getElementById("targetColumnInput");
    const placeholder = el("option", "", "Choose target column...");
    placeholder.value = "";
    const opts = [placeholder];

    preview.columns.forEach((col) => {
        const hint = preview.suggested_tasks[col] || "classification";
        const opt = el("option", "", `${col} (${hint})`);
        opt.value = col;
        opts.push(opt);
    });

    select.replaceChildren(...opts);
    select.disabled = false;
    // Default to last column (classic tabular ML convention) unless changed.
    if (preview.columns.length > 0) {
        select.value = preview.columns[preview.columns.length - 1];
        document.getElementById("taskTypeInput").value = "auto";
    }
}

async function deleteDataset(datasetId) {
    try {
        await apiRequest(`/datasets/${datasetId}`, "DELETE", null, true);
        if (state.selectedDatasetId === datasetId) {
            state.selectedDatasetId = null;
        }
        await Promise.all([loadDatasets(), loadExperiments()]);
    } catch (err) {
        setStatus("uploadMsg", err.message, "err");
    }
}

// ===== DRAG & DROP UPLOAD =====
function setPendingFile(file) {
    const hint = document.getElementById("dropzoneHint");
    if (!file) {
        state.pendingFile = null;
        hint.textContent = "No file selected";
        return;
    }
    if (!file.name.toLowerCase().endsWith(".csv")) {
        state.pendingFile = null;
        hint.textContent = "Unsupported format";
        setStatus("uploadMsg", "Only .csv files are accepted.", "err");
        return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
        state.pendingFile = null;
        hint.textContent = "File exceeds 10 MB limit";
        setStatus("uploadMsg", "CSV exceeds the 10 MB limit.", "err");
        return;
    }
    state.pendingFile = file;
    const sizeKb = (file.size / 1024).toFixed(1);
    hint.textContent = `${file.name} (${sizeKb} KB)`;
    setStatus("uploadMsg", "", "info");
}

function initUploadHandlers() {
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("csvFile");
    const uploadBtn = document.getElementById("uploadBtn");

    fileInput.addEventListener("change", () => {
        setPendingFile(fileInput.files[0] || null);
    });

    ["dragenter", "dragover"].forEach((evt) => {
        dropzone.addEventListener(evt, (e) => {
            e.preventDefault();
            dropzone.classList.add("is-dragover");
        });
    });

    ["dragleave", "drop"].forEach((evt) => {
        dropzone.addEventListener(evt, (e) => {
            e.preventDefault();
            dropzone.classList.remove("is-dragover");
        });
    });

    dropzone.addEventListener("drop", (e) => {
        const droppedFile = e.dataTransfer?.files?.[0] || null;
        setPendingFile(droppedFile);
    });

    uploadBtn.addEventListener("click", async () => {
        const file = state.pendingFile || fileInput.files[0];
        if (!file) {
            setStatus("uploadMsg", "Choose or drop a CSV file first.", "err");
            return;
        }

        uploadBtn.disabled = true;
        uploadBtn.textContent = "Uploading...";
        setStatus("uploadMsg", "Parsing CSV and inspecting schema...", "info");

        const formData = new FormData();
        formData.append("file", file);

        try {
            const uploaded = await apiUpload("/datasets/upload", formData);
            setStatus(
                "uploadMsg",
                `Uploaded ${uploaded.original_filename}: ${uploaded.rows.toLocaleString()} rows, ${uploaded.columns.length} columns.`,
                "ok"
            );
            fileInput.value = "";
            setPendingFile(null);
            await loadDatasets(uploaded.id);
        } catch (err) {
            setStatus("uploadMsg", err.message, "err");
        } finally {
            uploadBtn.disabled = false;
            uploadBtn.textContent = "Upload dataset";
        }
    });
}

// ===== TRAINING & HISTORY =====
function initTrainHandlers() {
    document.getElementById("datasetIdInput").addEventListener("change", (e) => {
        selectDataset(e.target.value);
    });

    const trainBtn = document.getElementById("trainBtn");
    trainBtn.addEventListener("click", async () => {
        const datasetId = Number(document.getElementById("datasetIdInput").value);
        const targetColumn = document.getElementById("targetColumnInput").value;
        const taskType = document.getElementById("taskTypeInput").value;
        const testSize = Number(document.getElementById("testSizeInput").value);

        if (!datasetId || !targetColumn) {
            setStatus("trainMsg", "Select both a dataset and a target column.", "err");
            return;
        }

        trainBtn.disabled = true;
        trainBtn.textContent = "Training pipelines...";
        setStatus("trainMsg", "Running imputation, scaling, encoding, and 4 models...", "info");

        try {
            const exp = await apiRequest(
                "/experiments/train",
                "POST",
                {
                    dataset_id: datasetId,
                    target_column: targetColumn,
                    task_type: taskType,
                    test_size: testSize,
                },
                true
            );
            setStatus(
                "trainMsg",
                `Completed (${exp.task_type}). Best model: ${exp.best_model}.`,
                "ok"
            );
            displayExperiment(exp);
            await loadExperiments();
        } catch (err) {
            setStatus("trainMsg", err.message, "err");
        } finally {
            trainBtn.disabled = false;
            trainBtn.textContent = "Train 4 models";
        }
    });
}

async function loadExperiments() {
    try {
        state.experiments = await apiRequest("/experiments/", "GET", null, true);
        renderHistoryList();
        if (!state.activeExperiment && state.experiments.length > 0) {
            displayExperiment(state.experiments[0]);
        }
    } catch (err) {
        console.error("Failed to load experiments:", err.message);
    }
}

function renderHistoryList() {
    const listEl = document.getElementById("historyList");
    document.getElementById("historyCount").textContent = `${state.experiments.length} runs`;

    if (state.experiments.length === 0) {
        listEl.replaceChildren(el("li", "empty-state", "No training runs recorded yet"));
        return;
    }

    const fragment = document.createDocumentFragment();
    state.experiments.forEach((exp) => {
        const isActive = state.activeExperiment?.id === exp.id;
        const li = el("li", `item-row${isActive ? " is-active" : ""}`);

        const main = el("div", "item-main");
        main.appendChild(
            el("div", "item-title", `${exp.dataset_name} → ${exp.target_column}`)
        );
        const dateStr = new Date(exp.created_at).toLocaleString();
        main.appendChild(
            el(
                "div",
                "item-meta",
                `${exp.task_type} · Best: ${exp.best_model || "N/A"} · ${dateStr}`
            )
        );
        main.addEventListener("click", () => displayExperiment(exp));

        const actions = el("div", "item-actions");
        const delBtn = el("button", "btn-inline danger", "Delete");
        delBtn.type = "button";
        wireInlineDelete(delBtn, () => deleteExperiment(exp.id));
        actions.appendChild(delBtn);

        li.append(main, actions);
        fragment.appendChild(li);
    });
    listEl.replaceChildren(fragment);
}

async function deleteExperiment(expId) {
    try {
        await apiRequest(`/experiments/${expId}`, "DELETE", null, true);
        if (state.activeExperiment?.id === expId) {
            state.activeExperiment = null;
            clearExperimentView();
        }
        await loadExperiments();
    } catch (err) {
        setStatus("trainMsg", err.message, "err");
    }
}

function clearExperimentView() {
    document.getElementById("emptyResults").hidden = false;
    document.getElementById("resultsTableWrap").hidden = true;
    document.getElementById("resultsVisuals").hidden = true;
    document.getElementById("bestModelBadge").hidden = true;
    document.getElementById("trainingWarnings").hidden = true;
    document.getElementById("predictCard").hidden = true;
}

// ===== BENCHMARK RENDERING =====
function formatScore(val, isPercent = false) {
    if (val === null || val === undefined || Number.isNaN(val)) return "—";
    return isPercent ? `${(val * 100).toFixed(1)}%` : Number(val).toFixed(4);
}

function displayExperiment(exp) {
    state.activeExperiment = exp;
    renderHistoryList();

    document.getElementById("emptyResults").hidden = true;
    document.getElementById("resultsTableWrap").hidden = false;
    document.getElementById("resultsVisuals").hidden = false;

    const taskLabel = exp.task_type === "regression" ? "Regression" : "Classification";
    document.getElementById("resultsSubtitle").textContent =
        `${exp.dataset_name} · Target: ${exp.target_column} · Task: ${taskLabel}`;

    const badge = document.getElementById("bestModelBadge");
    if (exp.best_model) {
        badge.textContent = `Best: ${exp.best_model}`;
        badge.hidden = false;
    } else {
        badge.hidden = true;
    }

    const warningsEl = document.getElementById("trainingWarnings");
    if (exp.warnings && exp.warnings.length > 0) {
        warningsEl.replaceChildren(...exp.warnings.map((w) => el("div", "warning-item", w)));
        warningsEl.hidden = false;
    } else {
        warningsEl.replaceChildren();
        warningsEl.hidden = true;
    }

    const table = document.getElementById("resultsTable");
    const thead = table.querySelector("thead");
    const tbody = table.querySelector("tbody");
    const isCls = exp.task_type !== "regression";

    const headers = isCls
        ? ["Model", "Accuracy", "Precision", "Recall", "F1 Score", "CV Score", "Fit Time"]
        : ["Model", "R² Score", "RMSE", "MAE", "CV R²", "Fit Time"];

    const hRow = el("tr");
    headers.forEach((h) => hRow.appendChild(el("th", "", h)));
    thead.replaceChildren(hRow);

    const rows = Object.entries(exp.results).map(([modelName, scores]) => {
        const tr = el("tr", modelName === exp.best_model ? "is-best" : "");
        tr.appendChild(el("td", "", modelName));

        if (isCls) {
            tr.appendChild(el("td", "", formatScore(scores.accuracy, true)));
            tr.appendChild(el("td", "", formatScore(scores.precision, true)));
            tr.appendChild(el("td", "", formatScore(scores.recall, true)));
            tr.appendChild(el("td", "", formatScore(scores.f1, true)));
            tr.appendChild(el("td", "", formatScore(scores.cv_score, true)));
        } else {
            tr.appendChild(el("td", "", formatScore(scores.r2, false)));
            tr.appendChild(el("td", "", formatScore(scores.rmse, false)));
            tr.appendChild(el("td", "", formatScore(scores.mae, false)));
            tr.appendChild(el("td", "", formatScore(scores.cv_score, false)));
        }

        const timeText =
            scores.train_time_ms !== undefined ? `${scores.train_time_ms} ms` : "—";
        tr.appendChild(el("td", "", timeText));
        return tr;
    });
    tbody.replaceChildren(...rows);

    renderResultsChart(exp);
    renderFeatureImportances(exp.feature_importances || []);
    renderPredictForm(exp);
}

function renderResultsChart(exp) {
    const canvas = document.getElementById("resultsChart");
    if (state.chartInstance) {
        state.chartInstance.destroy();
    }

    const labels = Object.keys(exp.results);
    const isCls = exp.task_type !== "regression";

    const datasets = isCls
        ? [
              {
                  label: "Accuracy (%)",
                  data: labels.map((name) => Number(((exp.results[name].accuracy || 0) * 100).toFixed(2))),
                  backgroundColor: "#2563eb",
                  borderRadius: 6,
              },
              {
                  label: "F1 Score (%)",
                  data: labels.map((name) =>
                      Number((((exp.results[name].f1 ?? exp.results[name].accuracy) || 0) * 100).toFixed(2))
                  ),
                  backgroundColor: "#059669",
                  borderRadius: 6,
              },
          ]
        : [
              {
                  label: "R² Score",
                  data: labels.map((name) => Number((exp.results[name].r2 || 0).toFixed(4))),
                  backgroundColor: "#2563eb",
                  borderRadius: 6,
              },
          ];

    state.chartInstance = new Chart(canvas, {
        type: "bar",
        data: { labels, datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: isCls
                ? { y: { beginAtZero: true, max: 100 } }
                : { y: { suggestedMin: 0, suggestedMax: 1 } },
        },
    });
}

function renderFeatureImportances(importances) {
    const panel = document.getElementById("importancePanel");
    const list = document.getElementById("importanceList");
    if (!importances || importances.length === 0) {
        panel.hidden = true;
        list.replaceChildren();
        return;
    }

    panel.hidden = false;
    const maxScore = Math.max(...importances.map((item) => item.importance), 0.01);
    const nodes = importances.slice(0, 8).map((item) => {
        const li = el("li");
        const top = el("div", "importance-item-top");
        top.appendChild(el("span", "", item.feature));
        top.appendChild(el("span", "importance-val", `${(item.importance * 100).toFixed(1)}%`));

        const barBg = el("div", "importance-bar-bg");
        const barFill = el("div", "importance-bar-fill");
        barFill.style.width = `${Math.max(4, (item.importance / maxScore) * 100)}%`;
        barBg.appendChild(barFill);

        li.append(top, barBg);
        return li;
    });
    list.replaceChildren(...nodes);
}

// ===== LIVE PREDICTION =====
function renderPredictForm(exp) {
    const card = document.getElementById("predictCard");
    const form = document.getElementById("predictForm");
    const output = document.getElementById("predictOutput");
    output.hidden = true;

    if (!exp.can_predict || !exp.feature_specs || exp.feature_specs.length === 0) {
        card.hidden = true;
        form.replaceChildren();
        return;
    }

    card.hidden = false;
    document.getElementById("predictSubtitle").textContent =
        `Scoring with saved ${exp.best_model} pipeline to predict '${exp.target_column}'.`;

    const fields = exp.feature_specs.map((spec) => {
        const wrapper = el("div", "field-group");
        const inputId = `pred_${spec.name}`;
        const label = el("label", "", spec.name);
        label.htmlFor = inputId;
        wrapper.appendChild(label);

        if (spec.kind === "categorical" && spec.options && spec.options.length > 0) {
            const select = el("select");
            select.id = inputId;
            select.name = spec.name;
            spec.options.forEach((optVal) => {
                const opt = el("option", "", optVal);
                opt.value = optVal;
                select.appendChild(opt);
            });
            select.value = String(spec.default ?? spec.options[0]);
            wrapper.appendChild(select);
        } else {
            const input = el("input");
            input.id = inputId;
            input.name = spec.name;
            input.type = spec.kind === "numeric" ? "number" : "text";
            if (spec.kind === "numeric") input.step = "any";
            input.value = String(spec.default ?? "");
            wrapper.appendChild(input);
        }
        return wrapper;
    });

    form.replaceChildren(...fields);
}

function initPredictHandler() {
    const form = document.getElementById("predictForm");
    const btn = document.getElementById("predictBtn");
    const output = document.getElementById("predictOutput");

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (!state.activeExperiment) return;

        const features = {};
        state.activeExperiment.feature_specs.forEach((spec) => {
            const field = form.elements.namedItem(spec.name);
            if (!field) return;
            features[spec.name] = spec.kind === "numeric" ? Number(field.value) : field.value;
        });

        btn.disabled = true;
        btn.textContent = "Predicting...";
        try {
            const res = await apiRequest(
                `/experiments/${state.activeExperiment.id}/predict`,
                "POST",
                { features },
                true
            );
            let summary = `${res.target_column}: ${res.prediction}`;
            if (res.probabilities) {
                const topProbs = Object.entries(res.probabilities)
                    .sort((a, b) => b[1] - a[1])
                    .slice(0, 3)
                    .map(([cls, p]) => `${cls} ${(p * 100).toFixed(1)}%`)
                    .join(" · ");
                summary += ` (${topProbs})`;
            }
            output.textContent = summary;
            output.hidden = false;
        } catch (err) {
            output.textContent = `Prediction failed: ${err.message}`;
            output.hidden = false;
        } finally {
            btn.disabled = false;
            btn.textContent = "Run prediction";
        }
    });
}

// ===== BOOTSTRAP =====
initHeader();
initUploadHandlers();
initTrainHandlers();
initPredictHandler();
loadDatasets();
loadExperiments();
