/* ── EED473 Computer Vision Lab · Frontend JS ── */

"use strict";

// ─────────────────────────────────────────────────────────────
// STATE
// ─────────────────────────────────────────────────────────────
const state = {
  singleFile: null,
  dualFile1:  null,
  dualFile2:  null,
};

// ─────────────────────────────────────────────────────────────
// HELPERS
// ─────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);

function showPreview(fileObj, imgEl, metaEl, previewWrap) {
  const url = URL.createObjectURL(fileObj);
  imgEl.src = url;
  const kb = (fileObj.size / 1024).toFixed(1);
  metaEl.textContent = `${fileObj.name}  ·  ${kb} KB`;
  previewWrap.style.display = "flex";
}

function statChip(label, value) {
  return `<span class="stat-chip"><strong>${label}:</strong> ${value}</span>`;
}

function setLoader(algo, show) {
  $(`loader-${algo}`).style.display = show ? "flex" : "none";
}
function setError(algo, msg) {
  const el = $(`error-${algo}`);
  if (msg) { el.textContent = `⚠ ${msg}`; el.style.display = "block"; }
  else      { el.style.display = "none"; }
}
function showResult(algo, data) {
  const resultEl = $(`result-${algo}`);
  const imgEl    = $(`img-${algo}`);
  const statsEl  = $(`stats-${algo}`);
  const dlEl     = $(`dl-${algo}`);

  imgEl.src = data.result_url + "?t=" + Date.now();   // cache-bust
  dlEl.href = `/download/${data.result_file}`;
  dlEl.setAttribute("download", data.result_file);

  // ── per-algo stats ──
  let chips = "";
  switch (algo) {
    case "kmeans":
      chips += statChip("K", data.K);
      chips += statChip("Compactness", data.compactness.toLocaleString());
      data.clusters.forEach(c => {
        chips += statChip(`C${c.id}`, `rgb(${c.R},${c.G},${c.B})`);
      });
      break;
    case "meanshift":
      chips += statChip("sp", data.sp);
      chips += statChip("sr", data.sr);
      chips += statChip("Regions ≈", data.regions);
      break;
    case "pyramid":
      chips += statChip("Levels", data.levels);
      data.sizes.forEach(s => {
        chips += statChip(`L${s.level}`, `${s.w}×${s.h}`);
      });
      break;
    case "canny":
      chips += statChip("Low threshold", data.low);
      chips += statChip("High threshold", data.high);
      chips += statChip("Edge density", data.density + "%");
      break;
    case "harris":
      chips += statChip("Total corners", data.total);
      chips += statChip("After NMS", data.shown);
      break;
    case "orb":
      chips += statChip("Ref keypoints", data.kp_ref);
      chips += statChip("Query keypoints", data.kp_query);
      chips += statChip("Good matches", data.good_matches);
      chips += statChip("RANSAC inliers", data.inliers);
      break;
    case "stereo":
      chips += statChip("Depth min", data.depth_min + " m");
      chips += statChip("Depth max", data.depth_max + " m");
      chips += statChip("Valid pixels", data.valid_pct + "%");
      break;
  }
  statsEl.innerHTML = chips;
  resultEl.style.display = "flex";
}

// ─────────────────────────────────────────────────────────────
// UPLOAD – SINGLE IMAGE
// ─────────────────────────────────────────────────────────────
function setupSingleUpload() {
  const zone    = $("singleUploadZone");
  const input   = $("singleFile");
  const preview = $("singlePreview");
  const img     = $("singlePreviewImg");
  const meta    = $("singleMeta");
  const algos   = $("singleAlgos");

  function onFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      alert("Please select a valid image file."); return;
    }
    state.singleFile = file;
    showPreview(file, img, meta, preview);
    algos.style.display = "grid";
  }

  input.addEventListener("change", () => onFile(input.files[0]));
  zone.addEventListener("click", e => {
    if (e.target === zone || e.target.classList.contains("upload-text") ||
        e.target.classList.contains("upload-icon"))
      input.click();
  });
  zone.addEventListener("dragover",  e => { e.preventDefault(); zone.classList.add("dragover"); });
  zone.addEventListener("dragleave", ()  => zone.classList.remove("dragover"));
  zone.addEventListener("drop",      e  => {
    e.preventDefault(); zone.classList.remove("dragover");
    onFile(e.dataTransfer.files[0]);
  });
}

// ─────────────────────────────────────────────────────────────
// UPLOAD – DUAL IMAGES
// ─────────────────────────────────────────────────────────────
function setupDualUpload() {
  function onFile(n, file) {
    if (!file || !file.type.startsWith("image/")) {
      alert("Please select a valid image file."); return;
    }
    state[`dualFile${n}`] = file;
    showPreview(
      file,
      $(`dualPreviewImg${n}`),
      $(`dualMeta${n}`),
      $(`dualPreview${n}`)
    );
    checkBothDual();
  }

  function checkBothDual() {
    const ready = state.dualFile1 && state.dualFile2;
    $("dualAlgos").style.display  = ready ? "grid"  : "none";
    $("dualPrompt").style.display = ready ? "none"  : "block";
  }

  [1, 2].forEach(n => {
    const zone  = $(`dualUploadZone${n}`);
    const input = $(`dualFile${n}`);
    input.addEventListener("change", () => onFile(n, input.files[0]));
    zone.addEventListener("dragover",  e => { e.preventDefault(); zone.classList.add("dragover"); });
    zone.addEventListener("dragleave", ()  => zone.classList.remove("dragover"));
    zone.addEventListener("drop",      e  => {
      e.preventDefault(); zone.classList.remove("dragover");
      onFile(n, e.dataTransfer.files[0]);
    });
  });
}

// ─────────────────────────────────────────────────────────────
// API CALLS
// ─────────────────────────────────────────────────────────────
async function runSingle(algo) {
  if (!state.singleFile) {
    alert("Please upload an image first."); return;
  }

  setError(algo, null);
  setLoader(algo, true);
  $(`result-${algo}`).style.display = "none";

  const btn = document.querySelector(`[data-algo="${algo}"] .btn-run`);
  btn.disabled = true;

  const fd = new FormData();
  fd.append("image", state.singleFile);

  // Extra params
  if (algo === "kmeans")    fd.append("k",      $("kmeansK").value);
  if (algo === "meanshift") { fd.append("sp", $("msSp").value); fd.append("sr", $("msSr").value); }
  if (algo === "pyramid")   fd.append("levels", $("pyrLevels").value);

  try {
    const res  = await fetch(`/api/${algo}`, { method: "POST", body: fd });
    const data = await res.json();
    if (data.ok) { showResult(algo, data); }
    else         { setError(algo, data.error || "Unknown error."); }
  } catch (err) {
    setError(algo, "Network error: " + err.message);
  } finally {
    setLoader(algo, false);
    btn.disabled = false;
  }
}

async function runDual(algo) {
  if (!state.dualFile1 || !state.dualFile2) {
    alert("Please upload both images first."); return;
  }

  setError(algo, null);
  setLoader(algo, true);
  $(`result-${algo}`).style.display = "none";

  const btn = document.querySelector(`[data-algo="${algo}"] .btn-run`);
  btn.disabled = true;

  const fd = new FormData();
  fd.append("image1", state.dualFile1);
  fd.append("image2", state.dualFile2);

  try {
    const res  = await fetch(`/api/${algo}`, { method: "POST", body: fd });
    const data = await res.json();
    if (data.ok) { showResult(algo, data); }
    else         { setError(algo, data.error || "Unknown error."); }
  } catch (err) {
    setError(algo, "Network error: " + err.message);
  } finally {
    setLoader(algo, false);
    btn.disabled = false;
  }
}

// ─────────────────────────────────────────────────────────────
// INIT
// ─────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  setupSingleUpload();
  setupDualUpload();

  // Smooth reveal for hero pills
  document.querySelectorAll(".pill").forEach((el, i) => {
    el.style.animationDelay = `${i * 0.06}s`;
    el.style.animation = "fadeUp .5s ease both";
  });
});
