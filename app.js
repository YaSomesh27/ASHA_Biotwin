
function renderMinorLabAlerts(alerts) {
  const card = document.getElementById("minorAlertsCard");
  const list = document.getElementById("minorAlertsList");
  const badge = document.getElementById("minorAlertCount");
  if (!card || !list || !badge) return;
  if (!alerts || !alerts.length) {
    card.style.display = "none";
    return;
  }
  card.style.display = "block";
  badge.textContent = `${alerts.length} Marker${alerts.length === 1 ? "" : "s"}`;
  list.innerHTML = "";
  alerts.forEach(a => {
    const div = document.createElement("div");
    div.className = "disease-box";
    div.innerHTML = `
      <div class="db-head">
        <h4>${a.marker}: ${a.value} <span class="st-badge st-${a.status}">${a.status}</span></h4>
        <span class="db-code">Ref: ${a.ref_range}</span>
      </div>
      <p class="db-text">${a.note}</p>
    `;
    list.appendChild(div);
  });
}


const CONDITION_LABELS = {
  diabetes_metabolic: "Diabetes / Insulin Resistance",
  dyslipidemia: "Dyslipidemia / Hyperlipidemia",
  hypertension: "Hypertension (Elevated BP)",
  hepatic_strain: "Hepatic Stress / Fatty Liver",
  renal_stress: "Renal Filtration Decline",
  anemia: "Anemia (Hematologic Deficit)",
  thyroid_dysfunction: "Thyroid Dysfunction"
};

async function fetchModelMetrics() {
  const res = await fetch("/api/model-metrics");
  const m = await res.json();
  if (document.getElementById("heroSpecificity")) {
    document.getElementById("heroSpecificity").textContent = `${m.healthy_cohort_specificity}%`;
  }
  document.getElementById("metricsAlgoBadge").textContent = m.algorithm;
  document.getElementById("metricsOverviewText").textContent =
    `Trained on ${m.training_samples} stratified clinical records (${m.feature_count} physiological & lifestyle features) anchored on your ${m.healthy_baseline_samples}-row synthetic healthy cohort. Healthy baseline specificity: ${m.healthy_cohort_specificity}%.`;

  const tbody = document.getElementById("metricsTbody");
  tbody.innerHTML = "";
  for (const [key, info] of Object.entries(m.models || {})) {
    const featStr = info.top_features.map(f => `${f.feature} (${(f.importance * 100).toFixed(1)}%)`).join(", ");
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${info.label}</strong></td>
      <td><span class="st-badge st-NORMAL">${info.accuracy}%</span></td>
      <td>${info.precision}%</td>
      <td>${info.recall}%</td>
      <td>${info.f1_score}%</td>
      <td><strong>${info.roc_auc}</strong></td>
      <td style="font-size:0.78rem;color:var(--text-muted);">${featStr}</td>
    `;
    tbody.appendChild(tr);
  }
}

function renderMLProbabilities(mlProbs) {
  const grid = document.getElementById("mlProbGrid");
  if (!grid || !mlProbs) return;
  grid.innerHTML = "";
  for (const [key, pct] of Object.entries(mlProbs)) {
    const color = pct >= 55 ? "#dc2626" : (pct >= 30 ? "#d97706" : "#16a34a");
    const div = document.createElement("div");
    div.className = "prob-item";
    div.innerHTML = `
      <div class="prob-top">
        <span>${CONDITION_LABELS[key] || key}</span>
        <span style="color:${color};">${pct}%</span>
      </div>
      <div class="prob-track">
        <div class="prob-fill" style="width:${Math.max(pct, 3)}%;background:${color};"></div>
      </div>
    `;
    grid.appendChild(div);
  }
}

let currentPatientData = {};
let allMedicines = [];
let heroBodyScene = null;
let miniBodyScene = null;

const SAMPLES = {
  metabolic: {
    age_years: 44, sex: "Male", bmi_kg_m2: 28.4,
    systolic_bp_mmHg: 142, diastolic_bp_mmHg: 91, resting_heart_rate_bpm: 82, body_temperature_C: 36.8,
    fasting_glucose_mg_dL: 138, hba1c_percent: 6.8,
    total_cholesterol_mg_dL: 234, ldl_cholesterol_mg_dL: 154, hdl_cholesterol_mg_dL: 38, triglycerides_mg_dL: 210,
    alt_U_L: 128, ast_U_L: 84, total_bilirubin_mg_dL: 1.1,
    creatinine_mg_dL: 0.98, egfr_mL_min: 94, potassium_mmol_L: 4.3,
    hemoglobin_g_dL: 14.5, wbc_10e3_uL: 7.2, mcv_fL: 88, tsh_mIU_L: 2.3,
    alcohol_use: "Regular", physical_activity: "Sedentary", smoking_status: "Non-smoker",
    symptom_screen: "Fatigue, post-meal drowsiness"
  },
  renal_anemia: {
    age_years: 52, sex: "Female", bmi_kg_m2: 23.1,
    systolic_bp_mmHg: 136, diastolic_bp_mmHg: 86, resting_heart_rate_bpm: 90, body_temperature_C: 36.7,
    fasting_glucose_mg_dL: 92, hba1c_percent: 5.4,
    total_cholesterol_mg_dL: 184, ldl_cholesterol_mg_dL: 105, hdl_cholesterol_mg_dL: 55, triglycerides_mg_dL: 118,
    alt_U_L: 24, ast_U_L: 22, total_bilirubin_mg_dL: 0.6,
    creatinine_mg_dL: 1.75, egfr_mL_min: 42, urea_mg_dL: 48, potassium_mmol_L: 5.3,
    hemoglobin_g_dL: 9.8, wbc_10e3_uL: 6.4, mcv_fL: 74, tsh_mIU_L: 5.8,
    alcohol_use: "None", physical_activity: "Low", smoking_status: "Non-smoker",
    symptom_screen: "Weakness, dizziness, mild ankle swelling"
  },
  healthy: {
    age_years: 27, sex: "Male", bmi_kg_m2: 22.1,
    systolic_bp_mmHg: 116, diastolic_bp_mmHg: 76, resting_heart_rate_bpm: 68, body_temperature_C: 36.7,
    fasting_glucose_mg_dL: 85, hba1c_percent: 5.1,
    total_cholesterol_mg_dL: 164, ldl_cholesterol_mg_dL: 90, hdl_cholesterol_mg_dL: 54, triglycerides_mg_dL: 98,
    alt_U_L: 22, ast_U_L: 21, total_bilirubin_mg_dL: 0.65,
    creatinine_mg_dL: 0.92, egfr_mL_min: 108, potassium_mmol_L: 4.1,
    hemoglobin_g_dL: 15.1, wbc_10e3_uL: 6.5, mcv_fL: 89, tsh_mIU_L: 2.0,
    alcohol_use: "None", physical_activity: "Active", smoking_status: "Non-smoker",
    symptom_screen: "None"
  }
};

/* =========================================================
   3D ROTATING HOLOGRAPHIC HUMAN BIO-TWIN ENGINE (THREE.JS)
   ========================================================= */
function init3DBodyViewer(containerId, isMini = false) {
  const container = document.getElementById(containerId);
  if (!container || typeof THREE === "undefined") return null;

  const width = container.clientWidth || (isMini ? 105 : 520);
  const height = container.clientHeight || (isMini ? 115 : 500);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
  camera.position.set(0, 0.2, isMini ? 5.6 : 5.2);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setSize(width, height);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.innerHTML = "";
  container.appendChild(renderer.domElement);

  const bodyGroup = new THREE.Group();
  scene.add(bodyGroup);

  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    wireframe: true,
    transparent: true,
    opacity: 0.24
  });
  const solidMat = new THREE.MeshPhongMaterial({
    color: 0x0ea5e9,
    emissive: 0x0369a1,
    emissiveIntensity: 0.35,
    transparent: true,
    opacity: 0.22,
    shininess: 90
  });

  function addAnatomicalPart(geo, x, y, z, rx = 0, ry = 0, rz = 0) {
    const mesh = new THREE.Mesh(geo, solidMat);
    const wire = new THREE.Mesh(geo, wireMat);
    mesh.position.set(x, y, z);
    wire.position.set(x, y, z);
    mesh.rotation.set(rx, ry, rz);
    wire.rotation.set(rx, ry, rz);
    bodyGroup.add(mesh);
    bodyGroup.add(wire);
  }

  // Sculpted Anatomical Silhouette (Head, Neck, Torso, Pelvis, Arms, Legs)
  addAnatomicalPart(new THREE.SphereGeometry(0.32, 18, 18), 0, 1.82, 0);
  addAnatomicalPart(new THREE.CylinderGeometry(0.13, 0.16, 0.25, 14), 0, 1.45, 0);
  addAnatomicalPart(new THREE.CylinderGeometry(0.48, 0.36, 1.05, 18), 0, 0.82, 0);
  addAnatomicalPart(new THREE.CylinderGeometry(0.36, 0.32, 0.38, 16), 0, 0.12, 0);

  // Arms
  addAnatomicalPart(new THREE.CylinderGeometry(0.11, 0.09, 0.65, 12), -0.62, 0.98, 0, 0, 0, 0.16);
  addAnatomicalPart(new THREE.CylinderGeometry(0.11, 0.09, 0.65, 12), 0.62, 0.98, 0, 0, 0, -0.16);
  addAnatomicalPart(new THREE.CylinderGeometry(0.085, 0.07, 0.62, 12), -0.74, 0.38, 0.05, -0.12, 0, 0.1);
  addAnatomicalPart(new THREE.CylinderGeometry(0.085, 0.07, 0.62, 12), 0.74, 0.38, 0.05, -0.12, 0, -0.1);

  // Legs
  addAnatomicalPart(new THREE.CylinderGeometry(0.16, 0.13, 0.82, 14), -0.21, -0.48, 0);
  addAnatomicalPart(new THREE.CylinderGeometry(0.16, 0.13, 0.82, 14), 0.21, -0.48, 0);
  addAnatomicalPart(new THREE.CylinderGeometry(0.12, 0.09, 0.82, 14), -0.21, -1.28, 0);
  addAnatomicalPart(new THREE.CylinderGeometry(0.12, 0.09, 0.82, 14), 0.21, -1.28, 0);

  // Glowing Internal Organ Telemetry Nodes
  const organNodes = {};
  function createOrganNode(key, colorHex, x, y, z, radius = 0.11) {
    const geo = new THREE.SphereGeometry(radius, 16, 16);
    const mat = new THREE.MeshBasicMaterial({ color: colorHex });
    const node = new THREE.Mesh(geo, mat);
    node.position.set(x, y, z);
    bodyGroup.add(node);
    organNodes[key] = node;
  }

  createOrganNode("Thyroid & Endocrine", 0x2dd4bf, 0, 1.42, 0.08, 0.08);
  createOrganNode("Cardiovascular & Lipids", 0xfb7185, 0.11, 1.02, 0.14, 0.12);
  createOrganNode("Liver (Hepatic)", 0xfbbf24, -0.16, 0.66, 0.14, 0.13);
  createOrganNode("Metabolic & Glucose", 0x38bdf8, 0.12, 0.56, 0.12, 0.11);
  createOrganNode("Kidney & Electrolytes", 0x818cf8, -0.15, 0.38, -0.1, 0.09);
  createOrganNode("Blood & Oxygen (CBC)", 0x34d399, 0.15, 0.38, -0.1, 0.09);

  // Holographic Base Scanner Ring + Moving Laser Sweep
  const ringGeo = new THREE.RingGeometry(1.15, 1.24, 48);
  const ringMat = new THREE.MeshBasicMaterial({ color: 0x14b8a6, side: THREE.DoubleSide, transparent: true, opacity: 0.45 });
  const baseRing = new THREE.Mesh(ringGeo, ringMat);
  baseRing.rotation.x = Math.PI / 2;
  baseRing.position.y = -1.72;
  scene.add(baseRing);

  const scanGeo = new THREE.RingGeometry(0.75, 0.82, 40);
  const scanMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.5 });
  const scanRing = new THREE.Mesh(scanGeo, scanMat);
  scanRing.rotation.x = Math.PI / 2;
  scene.add(scanRing);

  const light = new THREE.PointLight(0xffffff, 1.2, 20);
  light.position.set(3, 4, 5);
  scene.add(light);
  scene.add(new THREE.AmbientLight(0x406080, 1.2));

  // Mouse Drag Rotation Support
  let isDragging = false;
  let prevX = 0;
  renderer.domElement.addEventListener("mousedown", (e) => { isDragging = true; prevX = e.clientX; });
  window.addEventListener("mouseup", () => { isDragging = false; });
  window.addEventListener("mousemove", (e) => {
    if (!isDragging) return;
    bodyGroup.rotation.y += (e.clientX - prevX) * 0.012;
    prevX = e.clientX;
  });

  let clock = 0;
  function animate() {
    requestAnimationFrame(animate);
    clock += 0.025;
    if (!isDragging) {
      bodyGroup.rotation.y += 0.009;
    }
    scanRing.position.y = Math.sin(clock * 0.9) * 1.65;
    const pulse = 1 + Math.sin(clock * 3) * 0.14;
    Object.values(organNodes).forEach(n => n.scale.set(pulse, pulse, pulse));
    renderer.render(scene, camera);
  }
  animate();

  window.addEventListener("resize", () => {
    if (!container.clientWidth) return;
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, container.clientHeight);
  });

  return {
    updateOrganColors(organHealth) {
      for (const [sysName, info] of Object.entries(organHealth || {})) {
        const node = organNodes[sysName];
        if (node) {
          const hex = info.score >= 85 ? 0x10b981 : (info.score >= 60 ? 0xf59e0b : 0xef4444);
          node.material.color.setHex(hex);
        }
      }
    }
  };
}

/* =========================================================
   THEME & VIEW NAVIGATION
   ========================================================= */
function setTheme(themeClass, btnEl) {
  document.body.className = themeClass;
  document.querySelectorAll(".swatch").forEach(s => s.classList.remove("active"));
  if (btnEl) btnEl.classList.add("active");
}

function showLanding() {
  document.getElementById("landingView").style.display = "block";
  document.getElementById("workspaceView").style.display = "none";
  document.querySelectorAll(".nav-link").forEach(l => l.classList.remove("active"));
  document.getElementById("nav-home").classList.add("active");
}

function enterWorkspace(subTab = "overview") {
  document.getElementById("landingView").style.display = "none";
  document.getElementById("workspaceView").style.display = "flex";
  document.querySelectorAll(".nav-link").forEach(l => l.classList.remove("active"));
  if (subTab === "simulator") document.getElementById("nav-drugs").classList.add("active");
  else if (subTab === "biomarkers") document.getElementById("nav-matrix").classList.add("active");
  else if (subTab === "metrics") document.getElementById("nav-metrics").classList.add("active");
  else document.getElementById("nav-workspace").classList.add("active");

  if (!miniBodyScene) {
    miniBodyScene = init3DBodyViewer("miniBody3d", true);
  }
  switchWorkspaceTab(subTab);
}

function launchDemoCase(caseKey) {
  enterWorkspace("overview");
  const btnMap = { metabolic: "btn-case-metabolic", renal_anemia: "btn-case-renal", healthy: "btn-case-healthy" };
  loadSample(caseKey, document.getElementById(btnMap[caseKey]));
}

function switchWorkspaceTab(tabId) {
  document.querySelectorAll(".wtab-content").forEach(el => el.classList.remove("active"));
  document.querySelectorAll(".w-tab").forEach(el => el.classList.remove("active"));
  document.getElementById(`wtab-${tabId}`).classList.add("active");
  const tabBtn = document.querySelector(`.w-tab[data-tab="${tabId}"]`);
  if (tabBtn) tabBtn.classList.add("active");
}

/* =========================================================
   DATA & API INTEGRATION
   ========================================================= */
async function fetchMedicineCatalog() {
  const res = await fetch("/api/medicines");
  const data = await res.json();
  allMedicines = data.medicines || [];
  document.getElementById("medTotalCount").textContent = allMedicines.length;

  const categories = [...new Set(allMedicines.map(m => m.category))];
  const catSel = document.getElementById("medCatFilter");
  categories.forEach(c => {
    const opt = document.createElement("option");
    opt.value = c;
    opt.textContent = c;
    catSel.appendChild(opt);
  });

  const simSel = document.getElementById("simMedSelect");
  simSel.innerHTML = "";
  allMedicines.forEach(m => {
    const opt = document.createElement("option");
    opt.value = m.drug_name;
    opt.textContent = `${m.drug_name} — ${m.category}`;
    simSel.appendChild(opt);
  });

  renderMedicineCatalog(allMedicines);
  onSelectDrugForSim();
}

function renderMedicineCatalog(list) {
  const container = document.getElementById("medCatalogList");
  container.innerHTML = "";
  list.forEach(m => {
    const div = document.createElement("div");
    div.className = "med-row-card";
    div.onclick = () => jumpToDrugTester(m.drug_name);
    div.innerHTML = `
      <div>
        <h4>${m.drug_name} <span style="font-weight:400;color:var(--text-muted);">(${m.generic_salt})</span></h4>
        <p>Treats: ${m.indication_diseases.join(", ")} • Clearance: ${m.primary_clearance}</p>
      </div>
      <span class="dose-pill">Std: ${m.standard_dose_mg} mg</span>
    `;
    container.appendChild(div);
  });
}

function filterMedicineCatalog() {
  const q = document.getElementById("medSearch").value.toLowerCase();
  const cat = document.getElementById("medCatFilter").value;
  const filtered = allMedicines.filter(m => {
    const matchCat = cat === "ALL" || m.category === cat;
    const matchText = !q ||
      m.drug_name.toLowerCase().includes(q) ||
      m.generic_salt.toLowerCase().includes(q) ||
      m.category.toLowerCase().includes(q) ||
      m.indication_diseases.some(d => d.toLowerCase().includes(q));
    return matchCat && matchText;
  });
  renderMedicineCatalog(filtered);
}

function onSelectDrugForSim() {
  const name = document.getElementById("simMedSelect").value;
  const drug = allMedicines.find(m => m.drug_name === name);
  if (drug) {
    document.getElementById("simDose").value = drug.standard_dose_mg;
    document.getElementById("simFreq").value = 1;
  }
}

function jumpToDrugTester(drugName) {
  enterWorkspace("simulator");
  document.getElementById("simMedSelect").value = drugName;
  onSelectDrugForSim();
  runDrugSimulation();
}

function syncManualForm(d) {
  const map = {
    m_age: "age_years", m_sex: "sex", m_bmi: "bmi_kg_m2",
    m_sbp: "systolic_bp_mmHg", m_dbp: "diastolic_bp_mmHg", m_hr: "resting_heart_rate_bpm",
    m_temp: "body_temperature_C", m_gluc: "fasting_glucose_mg_dL", m_hba1c: "hba1c_percent",
    m_tc: "total_cholesterol_mg_dL", m_ldl: "ldl_cholesterol_mg_dL", m_hdl: "hdl_cholesterol_mg_dL",
    m_tg: "triglycerides_mg_dL", m_alt: "alt_U_L", m_ast: "ast_U_L", m_bili: "total_bilirubin_mg_dL",
    m_creat: "creatinine_mg_dL", m_egfr: "egfr_mL_min", m_k: "potassium_mmol_L",
    m_hb: "hemoglobin_g_dL", m_wbc: "wbc_10e3_uL", m_mcv: "mcv_fL", m_tsh: "tsh_mIU_L", m_alc: "alcohol_use"
  };
  for (const [id, key] of Object.entries(map)) {
    if (d[key] !== undefined && document.getElementById(id)) {
      document.getElementById(id).value = d[key];
    }
  }
}

function submitManualForm() {
  currentPatientData = {
    ...currentPatientData,
    age_years: Number(document.getElementById("m_age").value),
    sex: document.getElementById("m_sex").value,
    bmi_kg_m2: Number(document.getElementById("m_bmi").value),
    systolic_bp_mmHg: Number(document.getElementById("m_sbp").value),
    diastolic_bp_mmHg: Number(document.getElementById("m_dbp").value),
    resting_heart_rate_bpm: Number(document.getElementById("m_hr").value),
    body_temperature_C: Number(document.getElementById("m_temp").value),
    fasting_glucose_mg_dL: Number(document.getElementById("m_gluc").value),
    hba1c_percent: Number(document.getElementById("m_hba1c").value),
    total_cholesterol_mg_dL: Number(document.getElementById("m_tc").value),
    ldl_cholesterol_mg_dL: Number(document.getElementById("m_ldl").value),
    hdl_cholesterol_mg_dL: Number(document.getElementById("m_hdl").value),
    triglycerides_mg_dL: Number(document.getElementById("m_tg").value),
    alt_U_L: Number(document.getElementById("m_alt").value),
    ast_U_L: Number(document.getElementById("m_ast").value),
    total_bilirubin_mg_dL: Number(document.getElementById("m_bili").value),
    creatinine_mg_dL: Number(document.getElementById("m_creat").value),
    egfr_mL_min: Number(document.getElementById("m_egfr").value),
    potassium_mmol_L: Number(document.getElementById("m_k").value),
    hemoglobin_g_dL: Number(document.getElementById("m_hb").value),
    wbc_10e3_uL: Number(document.getElementById("m_wbc").value),
    mcv_fL: Number(document.getElementById("m_mcv").value),
    tsh_mIU_L: Number(document.getElementById("m_tsh").value),
    alcohol_use: document.getElementById("m_alc").value,
  };
  analyzePatient(currentPatientData);
  switchWorkspaceTab("overview");
}

function loadSample(key, btnEl) {
  document.querySelectorAll(".preset-pill").forEach(p => p.classList.remove("active"));
  if (btnEl) btnEl.classList.add("active");
  currentPatientData = { ...SAMPLES[key] };
  syncManualForm(currentPatientData);
  analyzePatient(currentPatientData);
}

async function handleReportUpload(event) {
  const file = event.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch("/api/upload-report", { method: "POST", body: fd });
  if (!res.ok) {
    alert("Failed to parse report file.");
    return;
  }
  const data = await res.json();
  currentPatientData = data.parsed_data;
  syncManualForm(currentPatientData);
  renderDashboard(data.analysis);
  switchWorkspaceTab("overview");
}

async function analyzePatient(patientData) {
  const res = await fetch("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ patient_data: patientData })
  });
  const analysis = await res.json();
  renderDashboard(analysis);
}

function renderDashboard(analysis) {
  const s = analysis.patient_summary;
  document.getElementById("headlineDiagnosis").textContent = s.headline_summary;
  document.getElementById("wellnessScore").textContent = s.wellness_score;

  if (heroBodyScene) heroBodyScene.updateOrganColors(analysis.organ_health);
  if (miniBodyScene) miniBodyScene.updateOrganColors(analysis.organ_health);

  document.getElementById("patientChips").innerHTML = `
    <span class="chip">Age: ${s.age_years} yrs • ${s.sex}</span>
    <span class="chip">Abnormal Markers: ${s.abnormal_count} / ${s.total_markers_evaluated}</span>
    <span class="chip">Alcohol: ${s.lifestyle.alcohol_use}</span>
    <span class="chip">Activity: ${s.lifestyle.physical_activity}</span>
    <span class="chip">Symptoms: ${s.symptoms}</span>
  `;

  renderMLProbabilities(analysis.ml_risk_probabilities);
  renderMinorLabAlerts(analysis.minor_lab_alerts);

  // Render 6 Organ Health Cards
  const organGrid = document.getElementById("organGrid");
  organGrid.innerHTML = "";
  for (const [sysName, info] of Object.entries(analysis.organ_health)) {
    const color = info.score >= 85 ? "#16a34a" : (info.score >= 60 ? "#d97706" : "#dc2626");
    const card = document.createElement("div");
    card.className = "organ-tile";
    card.innerHTML = `
      <div class="ot-head">
        <span>${sysName}</span>
        <span style="color:${color};font-weight:700;font-size:0.72rem;">${info.status}</span>
      </div>
      <div class="ot-val" style="color:${color};">${info.score}%</div>
      <div class="ot-track"><div class="ot-fill" style="width:${info.score}%;background:${color};"></div></div>
    `;
    organGrid.appendChild(card);
  }

  // Render Diagnosed Diseases
  const diseases = analysis.diagnosed_diseases || [];
  const activeCount = diseases[0]?.disease_code === "HEALTHY" ? 0 : diseases.length;
  document.getElementById("diseaseCountBadge").textContent = `${activeCount} Active Condition${activeCount === 1 ? "" : "s"}`;

  const dList = document.getElementById("diseasesList");
  dList.innerHTML = "";
  diseases.forEach(d => {
    const cls = d.disease_code === "HEALTHY" ? "optimal" : (d.severity.includes("High") ? "high" : "");
    const card = document.createElement("div");
    card.className = `disease-box ${cls}`;
    card.innerHTML = `
      <div class="db-head">
        <h4>${d.disease_name}</h4>
        <span class="db-code">ICD: ${d.disease_code} • ${d.severity}</span>
      </div>
      <p class="db-text">${d.clinical_explanation}</p>
      <div class="db-tags">${d.evidence_markers.map(e => `<span class="ev-chip">${e}</span>`).join("")}</div>
      <strong style="font-size:0.8rem;">Root Causes:</strong>
      <ul class="db-list">${d.primary_root_causes.map(r => `<li>${r}</li>`).join("")}</ul>
      <div class="db-tip"><strong>Clinical Focus:</strong> ${d.lifestyle_protocol}</div>
    `;
    dList.appendChild(card);
  });

  // Render Auto-Prescription Plan
  const rxList = document.getElementById("autoRxList");
  rxList.innerHTML = "";
  const rxItems = analysis.auto_prescription || [];
  if (!rxItems.length) {
    rxList.innerHTML = `<div class="rx-box"><div class="rx-title">No Medication Required</div><p class="rx-desc">Your synthetic baseline profile shows healthy organ function with no prescription needed.</p></div>`;
  } else {
    rxItems.forEach(rx => {
      const card = document.createElement("div");
      card.className = "rx-box";
      const avoidHtml = rx.avoid_drugs_for_this_patient.length
        ? `<div class="rx-warn">⚠️ Contraindicated for your labs (DO NOT TAKE): <strong>${rx.avoid_drugs_for_this_patient.join(", ")}</strong></div>`
        : "";
      card.innerHTML = `
        <div class="rx-head">
          <span>FOR: ${rx.for_disease.toUpperCase()}</span>
          <span class="badge-success">${rx.safety_verdict} (${rx.safety_score}/100)</span>
        </div>
        <div class="rx-title">${rx.recommended_medicine} <span style="font-size:0.78rem;font-weight:400;color:var(--text-muted);">(${rx.generic_salt})</span></div>
        <div class="rx-reg">Suggested Regimen: ${rx.suggested_regimen}</div>
        <p class="rx-desc">${rx.why_selected}</p>
        ${avoidHtml}
        ${rx.recommended_medicine !== "Specialist Physician Review Required"
          ? `<button class="btn-sim-link" onclick="jumpToDrugTester('${rx.recommended_medicine}')">Stress-Test Custom Dose in Virtual Lab →</button>`
          : ""}
      `;
      rxList.appendChild(card);
    });
  }

  // Render Biomarker Table
  document.getElementById("markerStatsBadge").textContent = `${s.abnormal_count} Abnormal / ${s.total_markers_evaluated} Evaluated`;
  const tbody = document.getElementById("biomarkerTbody");
  tbody.innerHTML = "";
  analysis.biomarkers.forEach(b => {
    const pct = Math.min(Math.max(((b.value - b.healthy_min) / ((b.healthy_max - b.healthy_min) || 1)) * 100, 5), 100);
    const barColor = b.status === "NORMAL" ? "#16a34a" : (b.status === "HIGH" ? "#dc2626" : "#d97706");
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${b.category}</td>
      <td><strong>${b.label}</strong></td>
      <td><strong>${b.value}</strong> ${b.unit}</td>
      <td>${b.healthy_min} – ${b.healthy_max} ${b.unit}</td>
      <td>
        <div style="width:95px;height:6px;background:var(--bg-subtle);border-radius:999px;overflow:hidden;">
          <div style="width:${pct}%;height:100%;background:${barColor};"></div>
        </div>
      </td>
      <td>${b.z_score > 0 ? "+" + b.z_score : b.z_score}</td>
      <td><span class="st-badge st-${b.status}">${b.status}</span></td>
    `;
    tbody.appendChild(tr);
  });

  if (allMedicines.length) {
    runDrugSimulation();
  }
}

async function runDrugSimulation() {
  const payload = {
    drug_name: document.getElementById("simMedSelect").value,
    prescribed_dose_mg: Number(document.getElementById("simDose").value),
    frequency_per_day: Number(document.getElementById("simFreq").value),
    patient_data: currentPatientData
  };
  const res = await fetch("/api/simulate-drug", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  const r = await res.json();

  document.getElementById("simResultOutput").innerHTML = `
    <div class="sim-box">
      <div class="verdict-strip vs-${r.verdict}">
        <span>${r.verdict_label}</span>
        <span>Safety: ${r.safety_score}/100</span>
      </div>
      <div style="font-size:0.8rem;color:var(--text-muted);margin-bottom:0.5rem;">
        <strong>${r.drug_name}</strong> (${r.generic_salt}) • ${r.category}<br/>
        Tested Regimen: <strong>${r.prescribed_regimen}</strong> (Max Ceiling: ${r.max_daily_dose_mg} mg/day) • Clearance: ${r.primary_clearance} (t½: ${r.half_life_hours}h)
      </div>
      <h5>Organ Clearance & Contraindication Check:</h5>
      <ul>${r.safety_reasons.map(x => `<li>${x}</li>`).join("")}</ul>
      <h5>Therapeutic Benefit Verdict (${r.benefit_label}):</h5>
      <ul>${r.benefit_analysis.map(x => `<li>${x}</li>`).join("")}</ul>
      <h5>Pharmacological Mechanism:</h5>
      <p style="font-size:0.8rem;color:var(--text-muted);">${r.mechanism}</p>
    </div>
  `;
}

window.addEventListener("DOMContentLoaded", async () => {
  heroBodyScene = init3DBodyViewer("body3dContainer", false);
  await fetchModelMetrics();
  await fetchMedicineCatalog();
  loadSample("metabolic", document.getElementById("btn-case-metabolic"));
});
