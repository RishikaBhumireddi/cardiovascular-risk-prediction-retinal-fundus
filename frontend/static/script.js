const form = document.getElementById("risk-form");
const resultBox = document.getElementById("result-box");
const evaluationBox = document.getElementById("evaluation-box");
const evaluationDrawer = document.getElementById("evaluation-drawer");
const evaluationToggle = document.getElementById("evaluation-toggle");
const evaluationClose = document.getElementById("evaluation-close");
const evaluationCloseButton = document.getElementById("evaluation-close-button");
const predictButton = document.getElementById("predict-btn");
const resetButton = document.getElementById("reset-btn");
const leftInput = document.getElementById("left-image");
const rightInput = document.getElementById("right-image");
const ageInput = document.getElementById("age");
const genderSelect = document.getElementById("gender");
const ageHint = document.getElementById("age-hint");
const genderHint = document.getElementById("gender-hint");
let latestResult = null;
let evaluationLoaded = false;
let autoFilledPatientId = null;
const MIN_AGE = 1;
const MAX_AGE = 110;

function escapeHtml(value) {
    return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}

function setupPreview(input, imageId, copyId, fallbackText) {
    const image = document.getElementById(imageId);
    const copy = document.getElementById(copyId);

    input.addEventListener("change", () => {
        const file = input.files[0];
        if (!file) {
            image.hidden = true;
            image.removeAttribute("src");
            copy.textContent = fallbackText;
            updatePatientAutofill();
            return;
        }

        const reader = new FileReader();
        reader.onload = () => {
            image.src = reader.result;
            image.hidden = false;
            copy.textContent = file.name;
            updatePatientAutofill();
        };
        reader.readAsDataURL(file);
    });
}

function markAutoFilledFields(isAutoFilled) {
    ageInput.closest(".field").classList.toggle("auto-filled", isAutoFilled);
    genderSelect.closest(".field").classList.toggle("auto-filled", isAutoFilled);
}

async function updatePatientAutofill() {
    const leftName = leftInput.files[0]?.name || "";
    const rightName = rightInput.files[0]?.name || "";

    if (!leftName && !rightName) {
        autoFilledPatientId = null;
        markAutoFilledFields(false);
        ageHint.textContent = "Age appears automatically for dataset images.";
        genderHint.textContent = "Dataset images auto-fill gender after upload. Other options use a neutral model value.";
        return;
    }

    try {
        const params = new URLSearchParams({ left: leftName, right: rightName });
        const response = await fetch(`/patient-meta?${params.toString()}`);
        const data = await response.json();

        if (!response.ok || data.error) {
            throw new Error(data.error || "Patient lookup failed.");
        }

        if (!data.matched) {
            if (autoFilledPatientId) {
                ageInput.value = "";
                genderSelect.value = "";
            }
            autoFilledPatientId = null;
            markAutoFilledFields(false);
            ageHint.textContent = `No dataset match found. Enter an age between ${MIN_AGE} and ${MAX_AGE}.`;
            genderHint.textContent = "No dataset match found. Choose the closest available option.";
            return;
        }

        ageInput.value = data.age;
        genderSelect.value = data.gender_value;
        autoFilledPatientId = data.patient_id;
        markAutoFilledFields(true);
        ageHint.textContent = `Auto-filled from dataset patient ${data.patient_id}.`;
        genderHint.textContent = `Auto-filled as ${data.gender_label} from dataset patient ${data.patient_id}.`;
    } catch (error) {
        markAutoFilledFields(false);
        ageHint.textContent = "Could not auto-fill age. Enter it manually.";
        genderHint.textContent = "Could not auto-fill gender. Choose it manually.";
    }
}

function setLoading(isLoading) {
    predictButton.disabled = isLoading;
    predictButton.classList.toggle("loading", isLoading);
    predictButton.querySelector(".btn-label").textContent = isLoading ? "Running analysis" : "Analyze";
}

function showLoading(title = "Running analysis", message = "Please wait while the report is prepared.") {
    resultBox.className = "loading-state";
    resultBox.innerHTML = `
        <div class="loading-dots" aria-hidden="true">
            <span></span><span></span><span></span>
        </div>
        <h4>${escapeHtml(title)}</h4>
        <p>${escapeHtml(message)}</p>
    `;
}

function validateAgeValue() {
    const rawValue = ageInput.value.trim();
    if (!rawValue && autoFilledPatientId) {
        return null;
    }

    if (!rawValue) {
        return "Enter age before running the analysis.";
    }

    if (ageInput.validity.badInput) {
        return `Enter a valid age between ${MIN_AGE} and ${MAX_AGE}.`;
    }

    const age = Number(rawValue);
    if (!Number.isFinite(age)) {
        return `Enter a valid age between ${MIN_AGE} and ${MAX_AGE}.`;
    }

    if (age < MIN_AGE || age > MAX_AGE) {
        return `Age must be between ${MIN_AGE} and ${MAX_AGE}.`;
    }

    return null;
}

function showError(message) {
    const certified = String(message).toLowerCase().includes("certified upload notice");
    const title = certified ? "Upload rejected" : "Analysis could not run";
    resultBox.className = "error-state";
    latestResult = null;
    resultBox.innerHTML = `
        <h4>${escapeHtml(title)}</h4>
        <p>${escapeHtml(message)}</p>
    `;
}

function renderDefinitionList(items) {
    return Object.entries(items)
        .map(([label, value]) => `
            <div>
                <dt>${escapeHtml(label)}</dt>
                <dd>${escapeHtml(value)}</dd>
            </div>
        `)
        .join("");
}

function gaugeColorClass(band) {
    if (band === "High") {
        return "#c66b6b";
    }
    if (band === "Medium") {
        return "#c39a31";
    }
    return "#2c8a63";
}

function renderFocusMeta(summary) {
    return `
        <div class="focus-meta">
            <span class="focus-pill">${escapeHtml(summary.region)}</span>
            <span class="focus-pill">${escapeHtml(summary.distribution)}</span>
            <span class="focus-pill">${escapeHtml(summary.focus_pattern)}</span>
            <span class="focus-pill">Hotspot ${summary.hotspot_share}%</span>
            <span class="focus-pill">Peak ${summary.peak_attention}%</span>
        </div>
    `;
}

function renderFeatureCard(eyeLabel, view) {
    if (!view) {
        return "";
    }

    return `
        <article class="feature-card">
            <img src="data:image/png;base64,${view.image}" alt="${escapeHtml(eyeLabel)} ${escapeHtml(view.label)}">
            <div>
                <span class="mini-label">${escapeHtml(eyeLabel)}</span>
                <h4>${escapeHtml(view.label)}</h4>
                ${view.status ? `<span class="feature-status">${escapeHtml(view.status)}</span>` : ""}
                <p>${escapeHtml(view.note)}</p>
            </div>
        </article>
    `;
}

function renderFeatureRows(featureViews) {
    if (!featureViews) {
        return "";
    }

    const rows = [
        ["optic_disc", "Optic-disc region"],
        ["vessel_structure", "Extracted vessel structure"],
        ["vessel_pattern", "Vessel pattern"],
        ["texture_map", "Texture variation"],
    ];

    return rows
        .map(([key, title]) => `
            <section class="feature-pair-row">
                <h3>${escapeHtml(title)}</h3>
                <div class="feature-pair-cards">
                    ${renderFeatureCard("Left eye", featureViews.left?.[key])}
                    ${renderFeatureCard("Right eye", featureViews.right?.[key])}
                </div>
            </section>
        `)
        .join("");
}

function renderImageExplanationCard(eyeKey, explanation) {
    if (!explanation) {
        return "";
    }

    const eyeLabel = eyeKey === "left" ? "Left eye" : "Right eye";
    const observations = (explanation.observations || [])
        .map((item) => `<li>${escapeHtml(item)}</li>`)
        .join("");
    const profile = explanation.profile || {};
    const metricChips = [
        profile.optic_disc_zone ? `Optic disc: ${profile.optic_disc_zone}` : "",
        profile.vessel_density !== undefined ? `Vessel coverage: ${profile.vessel_density}%` : "",
        profile.texture_score !== undefined ? `Texture score: ${profile.texture_score}` : "",
        profile.coverage !== undefined ? `Retina field: ${profile.coverage}%` : "",
    ]
        .filter(Boolean)
        .map((item) => `<span class="feature-metric">${escapeHtml(item)}</span>`)
        .join("");

    return `
        <article class="image-explanation-card ${eyeKey}">
            <span class="mini-label">${escapeHtml(eyeLabel)}</span>
            <h4>${escapeHtml(explanation.title)}</h4>
            <p>${escapeHtml(explanation.summary)}</p>
            <div class="feature-metric-row">${metricChips}</div>
            <ul>${observations}</ul>
            <div class="attention-note">
                <strong>Model focus:</strong>
                <span>${escapeHtml(explanation.model_attention)}</span>
            </div>
            <div class="attention-note signal-note">
                <strong>Image-specific finding:</strong>
                <span>These values are calculated from this uploaded fundus image, so each patient pair gets its own feature summary.</span>
            </div>
        </article>
    `;
}

function renderImageExplanations(explanations) {
    if (!explanations) {
        return "";
    }

    const cards = [
        renderImageExplanationCard("left", explanations.left),
        renderImageExplanationCard("right", explanations.right),
    ].join("");

    if (!cards.trim()) {
        return "";
    }

    return `
        <section class="image-explanation-section">
            <div class="section-head">
                <span class="section-chip">Image explanation</span>
                <h2>What each upload shows</h2>
            </div>
            <div class="image-explanation-grid">
                ${cards}
            </div>
        </section>
    `;
}

function renderCaseAccuracyCheck(check) {
    if (!check || !check.available) {
        return "";
    }

    const summary = check.is_match
        ? `${check.summary}: ${check.predicted_label}`
        : `${check.summary}: predicted ${check.predicted_label}, dataset ${check.true_label}`;
    return `<span class="info-chip">${escapeHtml(summary)}</span>`;
}

function renderResults(data) {
    const gaugeColor = gaugeColorClass(data.risk_band);
    latestResult = data;
    resultBox.className = `result-state result-${data.risk_band.toLowerCase()}`;
    resultBox.innerHTML = `
        <div class="result-top">
            <div class="gauge" style="--gauge-fill:${data.risk_probability}%; --gauge-color:${gaugeColor};">
                <div class="gauge-inner">
                    <span class="gauge-value">${data.risk_probability}%</span>
                    <span>Prediction score</span>
                </div>
            </div>

            <div class="result-summary">
                <span class="result-tag">${escapeHtml(data.risk_band)}</span>
                <h4>Report ready</h4>
                <p>${escapeHtml(data.risk_copy)}</p>
                <div class="info-chips">
                    <span class="info-chip">Age: ${data.patient.age}</span>
                    <span class="info-chip">Gender: ${escapeHtml(data.patient.gender)}</span>
                    <span class="info-chip">Confidence: ${data.confidence_probability}%</span>
                    ${renderCaseAccuracyCheck(data.case_accuracy_check)}
                </div>
                <div class="result-actions">
                    <button type="button" id="download-report-btn" class="ghost-btn">Download PDF report</button>
                </div>
            </div>
        </div>

        <div class="interpretation-grid">
            <article class="interpretation-card">
                <h4>Clinical interpretation</h4>
                <div class="detail-stack">
                    <span>${escapeHtml(data.clinical_interpretation.summary)}</span>
                    <span>${escapeHtml(data.clinical_interpretation.profile)}</span>
                    <span>${escapeHtml(data.clinical_interpretation.retinal_context)}</span>
                </div>
            </article>

            <article class="interpretation-card">
                <h4>Recommended follow-up</h4>
                <div class="detail-stack">
                    <span>${escapeHtml(data.clinical_interpretation.next_step)}</span>
                    <span>${escapeHtml(data.clinical_interpretation.lifestyle_priority)}</span>
                    <span>${escapeHtml(data.clinical_interpretation.safety_note)}</span>
                </div>
            </article>
        </div>

        ${renderImageExplanations(data.image_explanations)}

        <div class="gradcam-grid" id="focus-maps">
            <article class="gradcam-card">
                <img src="data:image/png;base64,${data.focus_maps.left.image}" alt="Retina focus map 1">
                <div>
                    <h4>Left eye Grad-CAM</h4>
                    <p>${escapeHtml(data.focus_maps.left.note)}</p>
                    <p class="focus-description">${escapeHtml(data.focus_maps.left.description)}</p>
                    ${renderFocusMeta(data.focus_maps.left)}
                </div>
            </article>

            <article class="gradcam-card">
                <img src="data:image/png;base64,${data.focus_maps.right.image}" alt="Retina focus map 2">
                <div>
                    <h4>Right eye Grad-CAM</h4>
                    <p>${escapeHtml(data.focus_maps.right.note)}</p>
                    <p class="focus-description">${escapeHtml(data.focus_maps.right.description)}</p>
                    ${renderFocusMeta(data.focus_maps.right)}
                </div>
            </article>
        </div>

        <section class="feature-section">
            <div class="section-head">
                <span class="section-chip">Retinal feature views</span>
                <h2>What the image shows</h2>
            </div>
            <p class="feature-intro">
                These views are extracted directly from the uploaded images. Each row compares the same retinal cue from the left and right eye side by side.
            </p>
            <div class="feature-pair-stack">
                ${renderFeatureRows(data.feature_views)}
            </div>
        </section>

        <div class="plan-grid" id="plans">
            <article class="plan-card">
                <h4>Diet plan</h4>
                <dl>${renderDefinitionList(data.plans.diet)}</dl>
            </article>

            <article class="plan-card">
                <h4>Workout plan</h4>
                <dl>${renderDefinitionList(data.plans.workout)}</dl>
            </article>
        </div>
    `;

    const downloadButton = document.getElementById("download-report-btn");
    if (downloadButton) {
        downloadButton.addEventListener("click", downloadReport);
    }
}

function renderEvaluation(data) {
    if (!evaluationBox) {
        return;
    }

    evaluationLoaded = true;
    evaluationBox.className = "evaluation-ready";
    evaluationBox.innerHTML = `
        <div class="metric-chips">
            <span class="metric-chip">Accuracy ${data.metrics.accuracy}%</span>
            <span class="metric-chip">Precision ${data.metrics.precision}%</span>
            <span class="metric-chip">Recall ${data.metrics.recall}%</span>
            <span class="metric-chip">F1 ${data.metrics.f1}%</span>
            <span class="metric-chip">ROC-AUC ${data.metrics.roc_auc}%</span>
        </div>

        <div class="plot-grid">
            <article class="plot-card">
                <h4>High-confidence confusion matrix</h4>
                <img src="data:image/png;base64,${data.plots.confusion_matrix}" alt="Confusion matrix">
            </article>

            <article class="plot-card">
                <h4>ROC curve</h4>
                <img src="data:image/png;base64,${data.plots.roc_curve}" alt="ROC curve">
            </article>
        </div>
    `;
}

function showEvaluationError(message) {
    if (!evaluationBox) {
        return;
    }

    evaluationLoaded = false;
    evaluationBox.className = "evaluation-error";
    evaluationBox.innerHTML = `
        <h4>Evaluation could not load</h4>
        <p>${escapeHtml(message)}</p>
    `;
}

async function loadEvaluation() {
    if (evaluationLoaded) {
        return;
    }

    try {
        const response = await fetch("/evaluation");
        const data = await response.json();

        if (!response.ok || data.error) {
            throw new Error(data.error || "Unknown evaluation error.");
        }

        renderEvaluation(data);
    } catch (error) {
        showEvaluationError(error.message);
    }
}

function openEvaluationDrawer() {
    if (!evaluationDrawer || !evaluationToggle) {
        return;
    }

    evaluationDrawer.hidden = false;
    evaluationDrawer.setAttribute("aria-hidden", "false");
    document.body.classList.add("drawer-open");
    evaluationToggle.classList.add("active");
    loadEvaluation();
}

function closeEvaluationDrawer() {
    if (!evaluationDrawer || !evaluationToggle) {
        return;
    }

    evaluationDrawer.hidden = true;
    evaluationDrawer.setAttribute("aria-hidden", "true");
    document.body.classList.remove("drawer-open");
    evaluationToggle.classList.remove("active");
}

async function downloadReport() {
    if (!latestResult) {
        showError("Run an analysis before downloading the report.");
        return;
    }

    const button = document.getElementById("download-report-btn");
    const originalLabel = button ? button.textContent : "Download PDF report";

    if (button) {
        button.disabled = true;
        button.textContent = "Building PDF...";
    }

    try {
        const response = await fetch("/report", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify(latestResult),
        });

        if (!response.ok) {
            const data = await response.json();
            throw new Error(data.error || "Could not export the report.");
        }

        const blob = await response.blob();
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = "cardiovascular-risk-report.pdf";
        document.body.appendChild(link);
        link.click();
        link.remove();
        URL.revokeObjectURL(url);
    } catch (error) {
        window.alert(error.message);
    } finally {
        if (button) {
            button.disabled = false;
            button.textContent = originalLabel;
        }
    }
}

async function runPrediction(event) {
    event.preventDefault();

    const ageError = validateAgeValue();
    if (ageError) {
        showError(ageError);
        return;
    }

    setLoading(true);
    showLoading();

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: new FormData(form),
        });
        const data = await response.json();

        if (!response.ok || data.error) {
            throw new Error(data.error || "Unknown prediction error.");
        }

        renderResults(data);
    } catch (error) {
        showError(error.message);
    } finally {
        setLoading(false);
    }
}

function resetForm() {
    form.reset();
    autoFilledPatientId = null;
    markAutoFilledFields(false);
    ageHint.textContent = "Age appears automatically for dataset images.";
    genderHint.textContent = "Dataset images auto-fill gender after upload. Other options use a neutral model value.";

    for (const [imageId, copyId, fallbackText] of [
        ["left-preview", "left-upload-copy", "Choose left image"],
        ["right-preview", "right-upload-copy", "Choose right image"],
    ]) {
        const image = document.getElementById(imageId);
        const copy = document.getElementById(copyId);
        image.hidden = true;
        image.removeAttribute("src");
        copy.textContent = fallbackText;
    }

    resultBox.className = "empty-state";
    resultBox.innerHTML = `
        <div class="empty-orb">&#9673;</div>
        <h4>Ready when you are</h4>
        <p>Upload the images and run the analysis.</p>
    `;
    latestResult = null;
}

ageInput.addEventListener("input", () => {
    const ageError = validateAgeValue();
    if (autoFilledPatientId && !ageError) {
        ageHint.textContent = `Auto-filled from dataset patient ${autoFilledPatientId}.`;
        return;
    }

    ageHint.textContent = ageError || `Enter an age between ${MIN_AGE} and ${MAX_AGE}.`;
});

setupPreview(leftInput, "left-preview", "left-upload-copy", "Choose left image");
setupPreview(rightInput, "right-preview", "right-upload-copy", "Choose right image");
form.addEventListener("submit", runPrediction);
resetButton.addEventListener("click", resetForm);
if (evaluationToggle) {
    evaluationToggle.addEventListener("click", openEvaluationDrawer);
}
if (evaluationClose) {
    evaluationClose.addEventListener("click", closeEvaluationDrawer);
}
if (evaluationCloseButton) {
    evaluationCloseButton.addEventListener("click", closeEvaluationDrawer);
}
document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && evaluationDrawer && !evaluationDrawer.hidden) {
        closeEvaluationDrawer();
    }
});
