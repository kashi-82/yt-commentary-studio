const state = {
  catalog: null,
  jobId: null,
  source: null,
  selected: { "en-US": true, "ur-PK": true },
  voices: {},
  jobStartedAt: null,
  elapsedTimer: null,
  presets: [],
  editorJob: null,
  editorDirty: false,
  looks: [],
  captions: { shorts: "Bold Word-Highlight Karaoke", long: "Documentary Clean" },
  captionTarget: "shorts",
  template: "Auto",
  templates: [],
  sourceMode: "file",
  category: "All",
  style: "Documentary",
  jobStatus: "",
};

const STYLES = [
  ["Documentary", "Calm and cinematic, for almost any footage"],
  ["Storytelling", "One person, one goal, feelings and small details"],
  ["Explainer", "Shows how and why it works, in simple words"],
  ["High-Retention Hook", "Fast and punchy, a new reason to stay every few seconds"],
  ["Movie Recap", "Retells a film or series scene like a friend would"],
  ["Funny Reaction", "Dry jokes and playful comments"],
  ["Mystery", "One clue at a time, quiet and tense"],
  ["Expert Breakdown", "A professional judges the technique"],
  ["News Report", "The key fact first, neutral and exact"],
  ["Motivational", "The effort behind it and one honest lesson"],
];

const SWATCHES = [["#ffd700", "Yellow"], ["#c8f04b", "Lime"], ["#4be0ff", "Cyan"], ["#ff6a45", "Orange"], ["#ff5fa2", "Pink"], ["#ffffff", "White"]];
const STATUS = { queued: "Waiting", running: "Working", review: "Script ready for review", completed: "Finished", waiting: "Will try again", failed: "Failed", cancelled: "Cancelled", interrupted: "Interrupted", paused: "Paused" };
const calm = matchMedia("(prefers-reduced-motion: reduce)");
let toastTimer = 0;

function notify(message) {
  const toast = document.getElementById("toast");
  toast.textContent = message;
  // Shown again each time, so it also sits above an open dialog.
  if (toast.matches(":popover-open")) toast.hidePopover();
  toast.showPopover();
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.hidePopover(), 7000);
}

/** Yes or no, or a line of text when `value` is given. Resolves to null when cancelled. */
function ask(text, { value, ok = "OK" } = {}) {
  const dialog = document.getElementById("askDialog");
  const input = document.getElementById("askInput");
  document.getElementById("askText").textContent = text;
  document.getElementById("askOk").textContent = ok;
  input.hidden = value === undefined;
  input.value = value ?? "";
  dialog.returnValue = "cancel";
  dialog.showModal();
  if (!input.hidden) input.select();
  return new Promise((resolve) => {
    dialog.addEventListener("close", () => {
      resolve(dialog.returnValue === "ok" ? (input.hidden ? true : input.value.trim()) : null);
    }, { once: true });
  });
}

const ACTIVE = ["queued", "running"];

async function api(url, options = {}) {
  const init = { ...options };
  if (init.json !== undefined) {
    init.body = JSON.stringify(init.json);
    init.headers = { "Content-Type": "application/json" };
    delete init.json;
  }
  const response = await fetch(url, init);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "The studio could not do that. Check the values and try again.");
  }
  return data;
}

async function boot() {
  const [health, catalog] = await Promise.all([
    fetch("/api/health").then((r) => r.json()),
    fetch("/api/catalog").then((r) => r.json()),
  ]);
  state.catalog = catalog;
  renderHealth(health);
  renderRevision(health.revision);
  bindCaptions();
  renderLanguages(catalog);
  bindForm();
  bindSheets();
  loadStyles();
  loadTemplates();
  loadLooks();
  bindCatalogTools();
  bindUpdateButton();
  bindCookieSetting();
  bindResumeSetting();
  bindExportSetting();
  bindSourceCheck();
  bindPresets();
  await loadPresets();
  await restoreJobs();
}

async function restoreJobs() {
  const data = await fetch("/api/jobs").then((r) => r.json());
  const jobs = data.jobs || [];
  renderHistory(jobs);
  const interrupted = jobs.filter((job) => job.status === "interrupted" || job.status === "paused");
  if (interrupted.length) {
    notify(`${interrupted.length} job${interrupted.length === 1 ? "" : "s"} stopped before finishing. Open ${interrupted.length === 1 ? "it" : "one"} and press Resume.`);
  }
  if (!jobs.length) return;
  const latest = interrupted[0] || jobs[0];
  state.jobStartedAt = (latest.created_at || Date.now() / 1000) * 1000;
  document.getElementById("jobEmpty").hidden = true;
  document.getElementById("jobLive").hidden = false;
  paintJob(latest);
  requestAnimationFrame(() => {
    const logBox = document.getElementById("logBox");
    logBox.scrollTop = logBox.scrollHeight;
  });
  if (latest.status === "completed") paintOutputs(latest);
  if (latest.status === "queued" || latest.status === "running") watchJob(latest.id);
}

function renderHistory(jobs) {
  const root = document.getElementById("outputs");
  let history = root.querySelector(".history");
  if (!history) {
    history = document.createElement("div");
    history.className = "history";
    root.prepend(history);
  }
  history.hidden = !jobs.length;
  history.innerHTML = `<h3>Recent jobs</h3>` + jobs.slice(0, 8).map((job) => {
    const langs = Object.keys(job.outputs?.languages || {}).join(", ");
    return `<button type="button" class="history-item" data-job="${job.id}"><b>${escapeHtml(job.source_name || "video")}</b><small><span class="status ${escapeHtml(job.status)}">${escapeHtml(STATUS[job.status] || job.status)}</span>${langs ? ` · ${escapeHtml(langs)}` : ""}</small></button>`;
  }).join("");
  history.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", async () => {
      const job = await fetch(`/api/jobs/${button.dataset.job}`).then((r) => r.json());
      if (state.source) state.source.close();
      state.jobId = job.id;
      state.jobStartedAt = (job.created_at || 0) * 1000;
      clearOutputs();
      document.getElementById("jobEmpty").hidden = true;
      document.getElementById("jobLive").hidden = false;
      paintJob(job);
      requestAnimationFrame(() => {
        const logBox = document.getElementById("logBox");
        logBox.scrollTop = logBox.scrollHeight;
      });
      if (job.status === "completed") paintOutputs(job);
      if (job.status === "queued" || job.status === "running") watchJob(job.id);
    });
  });
}

function renderHealth(health) {
  const line = (ok, text) => `<span class="${ok ? "" : "off"}">${escapeHtml(text)}</span>`;
  document.getElementById("hwCard").innerHTML = `<b>${escapeHtml(health.gpu?.name || "No NVIDIA GPU")}</b>`
    + line(health.encoder?.name, health.encoder?.name || "No video encoder")
    + line(health.ollama, health.ollama ? "Script model ready" : "Ollama is offline")
    + line(health.faster_whisper, health.faster_whisper ? "Transcription ready" : "Whisper not installed")
    + line(health.kokoro_model, health.kokoro_model ? "Kokoro voices ready" : "Online voices only");
}

function renderRevision(revision) {
  document.getElementById("revisionLabel").textContent = revision ? `Version ${revision.running_commit || revision.commit}` : "Version unknown";
}

function renderUpdate(status) {
  state.update = status;
  renderRevision(status);
  const ready = Boolean(status.update_available);
  document.getElementById("updateCard").classList.toggle("ready", ready);
  const button = document.getElementById("updateBtn");
  button.classList.toggle("ghost", !ready);
  button.textContent = ready ? "Update now" : "Check for updates";
  const changes = document.getElementById("updateChanges");
  changes.hidden = !ready;
  changes.querySelector("ul").innerHTML = (status.changes || []).map((item) => `<li>${escapeHtml(item)}</li>`).join("");
}

/** The button lights up by itself. Asking the remote is slower, so that happens less often. */
function bindUpdateButton() {
  document.getElementById("updateBtn").addEventListener("click", () => act(checkOrUpdate));
  const look = async (fetchRemote) => {
    if (document.getElementById("updateBtn").disabled) return;
    try {
      renderUpdate(await api(`/api/system/update-status?fetch=${fetchRemote}`));
    } catch { /* The next look tries again. */ }
  };
  look(true);
  setInterval(() => look(false), 60_000);
  setInterval(() => look(true), 30 * 60_000);
  addEventListener("focus", () => look(false));
}

async function checkOrUpdate() {
  const button = document.getElementById("updateBtn");
  button.disabled = true;
  try {
    if (!state.update?.update_available) {
      button.textContent = "Checking…";
      const status = await api("/api/system/update-status");
      renderUpdate(status);
      if (!status.update_available) button.textContent = "Up to date";
      return;
    }
    button.textContent = "Updating…";
    const result = await api("/api/system/update", { method: "POST" });
    if (result.message) notify(result.message);
    if (result.pip && !result.pip.ok) notify("Some components could not be updated. Check the internet connection and try again later.");
    const before = (await api("/api/ping")).run;
    await api("/api/system/restart", { method: "POST" });
    button.textContent = "Restarting…";
    await waitForRestart(before);
  } catch (err) {
    renderUpdate(state.update || {});
    throw err;
  } finally {
    button.disabled = false;
  }
}

async function waitForRestart(before) {
  for (let tries = 0; tries < 120; tries += 1) {
    await new Promise((resolve) => setTimeout(resolve, 500));
    try {
      if ((await api("/api/ping")).run !== before) {
        location.reload();
        return;
      }
    } catch { /* Not up yet. */ }
  }
  throw new Error("The studio did not come back. Close it and open it again.");
}

function bindCatalogTools() {
  ["voiceSearch", "engineFilter", "pinnedOnly", "topOnly"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => renderLanguages(state.catalog));
    document.getElementById(id).addEventListener("change", () => renderLanguages(state.catalog));
  });
  document.querySelectorAll("#genderPills .gender-pill").forEach((pill) => {
    pill.addEventListener("click", () => setGenderFilter(pill.dataset.gender || ""));
  });
}

function setGenderFilter(gender) {
  document.getElementById("genderFilter").value = gender;
  document.querySelectorAll(".gender-pill").forEach((pill) => {
    pill.classList.toggle("active", (pill.dataset.gender || "") === gender);
  });
  renderLanguages(state.catalog);
}

function catalogFilters() {
  return {
    query: (document.getElementById("voiceSearch").value || "").trim().toLowerCase(),
    engine: document.getElementById("engineFilter").value,
    gender: document.getElementById("genderFilter").value,
    pinnedOnly: document.getElementById("pinnedOnly").checked,
    topOnly: document.getElementById("topOnly").checked,
  };
}

function voiceMatches(voice, filters) {
  if (filters.engine && voice.engine !== filters.engine) return false;
  if (filters.gender && String(voice.gender || "").toLowerCase() !== filters.gender) return false;
  if (filters.topOnly && voice.tier !== "ultra" && voice.tier !== "recommended") return false;
  if (!filters.query) return true;
  const hay = [voice.label, voice.display_label, voice.voice, voice.engine, voice.gender, voice.locale, voice.country, voice.language_name, voice.tier, voice.badge]
    .join(" ")
    .toLowerCase();
  return hay.includes(filters.query);
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function languageMatches(lang, voices, filters) {
  if (filters.pinnedOnly && !lang.pinned) return false;
  const langHay = [lang.code, lang.iso, lang.label, lang.language_name, lang.country].join(" ").toLowerCase();
  const narrowed = Boolean(filters.engine || filters.gender || filters.topOnly);
  if (filters.query && langHay.includes(filters.query)) return narrowed ? voices.length > 0 : true;
  if (filters.query || narrowed) return voices.length > 0;
  return true;
}

function renderLanguages(catalog) {
  const filters = catalogFilters();
  const counts = catalog.counts || {};
  document.getElementById("catalogStats").textContent =
    `${counts.languages || catalog.languages.length} languages · ${counts.voices || 0} voices`;

  const pinnedRoot = document.getElementById("pinnedRow");
  pinnedRoot.innerHTML = "";
  (catalog.pinned || []).forEach((code) => {
    const lang = catalog.languages.find((item) => item.code === code);
    if (!lang) return;
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `pin-chip${state.selected[code] ? " active" : ""}`;
    chip.textContent = lang.language_name || lang.label;
    chip.addEventListener("click", () => {
      state.selected[code] = !state.selected[code];
      if (!state.selected[code]) delete state.selected[code];
      renderLanguages(catalog);
    });
    pinnedRoot.appendChild(chip);
  });

  const root = document.getElementById("langGrid");
  root.innerHTML = "";
  catalog.languages.forEach((lang) => {
    const voices = (catalog.voices[lang.code] || []).filter((voice) => voiceMatches(voice, filters));
    if (!languageMatches(lang, voices, filters) && !state.selected[lang.code]) return;
    const row = document.createElement("label");
    row.className = "lang-row";
    row.innerHTML = `
      <span><input type="checkbox" name="lang" value="${escapeHtml(lang.code)}" ${state.selected[lang.code] ? "checked" : ""}/> ${escapeHtml(lang.label)}</span>
      <small>${(catalog.voices[lang.code] || []).length} voices${lang.rtl ? " · RTL" : ""}</small>
    `;
    row.querySelector("input").addEventListener("change", (event) => {
      if (event.target.checked) state.selected[lang.code] = true;
      else delete state.selected[lang.code];
      renderSelectedVoices(catalog);
      renderLanguages(catalog);
    });
    root.appendChild(row);
  });
  renderSelectedVoices(catalog);
}

function groupedVoiceOptions(voices) {
  const groups = [
    ["ultra", "Ultra realistic"],
    ["recommended", "Top picks"],
    ["standard", "More voices"],
  ];
  return groups.map(([tier, title]) => {
    const items = voices.filter((voice) => voice.tier === tier);
    if (!items.length) return "";
    return `<optgroup label="${escapeHtml(title)}">${items.map((voice) => `<option value="${escapeHtml(voice.id)}">${escapeHtml((voice.display_label || voice.label).replace(/^[^\p{L}\p{N}]+/u, ""))}</option>`).join("")}</optgroup>`;
  }).join("");
}

function renderSelectedVoices(catalog) {
  syncCaptionLanguages();
  renderSummary();
  const root = document.getElementById("selectedVoices");
  const filters = catalogFilters();
  const selected = Object.keys(state.selected);
  if (!selected.length) {
    root.innerHTML = `<p class="empty">Select at least one language to choose and preview a voice.</p>`;
    return;
  }
  root.innerHTML = selected.map((code) => {
    const lang = catalog.languages.find((item) => item.code === code) || { label: code };
    let voices = catalog.voices[code] || [];
    if (filters.topOnly) voices = voices.filter((voice) => voice.tier === "ultra" || voice.tier === "recommended");
    if (filters.engine) voices = voices.filter((voice) => voice.engine === filters.engine);
    if (filters.gender) voices = voices.filter((voice) => String(voice.gender || "").toLowerCase() === filters.gender);
    const current = state.voices[code] && voices.some((voice) => voice.id === state.voices[code]) ? state.voices[code] : (voices[0] && voices[0].id);
    if (current) state.voices[code] = current;
    const voice = voices.find((item) => item.id === current);
    const note = !voice ? "" : voice.tier === "ultra" ? "Ultra realistic" : voice.tier === "recommended" ? "Top pick" : "Standard voice";
    const options = voices.length ? groupedVoiceOptions(voices) : `<option value="">No matching voices</option>`;
    return `
      <article class="voice-card">
        <header><strong>${escapeHtml(lang.label)}</strong><small>${note}</small></header>
        <select data-voice-for="${escapeHtml(code)}" aria-label="Voice for ${escapeHtml(lang.label)}">${options}</select>
        <button type="button" class="ghost" data-preview-for="${escapeHtml(code)}" ${current ? "" : "disabled"}>Preview</button>
        <button type="button" class="icon-btn" data-remove="${escapeHtml(code)}" aria-label="Remove ${escapeHtml(lang.label)}">×</button>
      </article>
    `;
  }).join("");
  root.querySelectorAll("[data-remove]").forEach((button) => {
    button.addEventListener("click", () => {
      delete state.selected[button.dataset.remove];
      renderLanguages(catalog);
    });
  });
  root.querySelectorAll("select[data-voice-for]").forEach((select) => {
    select.value = state.voices[select.dataset.voiceFor] || select.value;
    select.addEventListener("change", () => {
      state.voices[select.dataset.voiceFor] = select.value;
      renderSelectedVoices(catalog);
    });
  });
  root.querySelectorAll("button[data-preview-for]").forEach((button) => {
    button.addEventListener("click", () => previewVoice(button.dataset.previewFor, button));
  });
}

async function previewVoice(language, button) {
  const voiceId = state.voices[language];
  if (!voiceId) return;
  button.disabled = true;
  button.textContent = "Playing…";
  try {
    const response = await fetch("/api/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ language, voice_id: voiceId, speed: Number(document.getElementById("voiceSpeed").value),
        mood: document.getElementById("voiceMood").value, style: state.style }),
    });
    if (!response.ok) {
      const err = await response.json().catch(() => ({ detail: "Preview failed" }));
      throw new Error(err.detail || "Preview failed");
    }
    const blob = await response.blob();
    const audio = document.getElementById("previewAudio");
    audio.hidden = false;
    audio.src = URL.createObjectURL(blob);
    await audio.play();
  } catch (err) {
    notify(err.message);
  } finally {
    button.disabled = false;
    button.textContent = "Preview";
  }
}

function speedText(value) {
  return `${Number(value).toFixed(2)}x`;
}

function bindSpeed(input, label) {
  input.addEventListener("input", () => { label.textContent = speedText(input.value); });
}

function bindForm() {
  bindSpeed(document.getElementById("voiceSpeed"), document.getElementById("voiceSpeedLabel"));
  const video = document.getElementById("video");
  const drop = document.getElementById("dropZone");
  video.addEventListener("change", () => {
    showFiles(video.files);
  });
  drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    drop.classList.add("over");
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    if (e.dataTransfer.files[0]) {
      video.files = e.dataTransfer.files;
      showFiles(video.files);
    }
  });
  const form = document.getElementById("jobForm");
  form.addEventListener("submit", onSubmit);
  form.addEventListener("input", renderSummary);
  document.getElementById("formatChips").addEventListener("change", syncFormat);
  bindLinks();
  const editor = document.getElementById("scriptEditor");
  editor.addEventListener("input", () => { state.editorDirty = true; });
  editor.addEventListener("cancel", (event) => {
    event.preventDefault();
    leaveEditor();
  });
  syncFormat();
}

function showFiles(files) {
  const list = document.getElementById("fileList");
  list.querySelectorAll("video").forEach((clip) => URL.revokeObjectURL(clip.src));
  list.replaceChildren(...[...files].map((file) => {
    const item = document.createElement("li");
    item.innerHTML = `<video muted preload="metadata"></video><div><b></b><small></small></div>`;
    const clip = item.querySelector("video");
    clip.src = `${URL.createObjectURL(file)}#t=0.5`;
    item.querySelector("b").textContent = file.name;
    const size = file.size > 1e9 ? `${(file.size / 1e9).toFixed(1)} GB` : `${Math.max(file.size / 1e6, 0.1).toFixed(1)} MB`;
    item.querySelector("small").textContent = size;
    clip.addEventListener("loadedmetadata", () => {
      if (Number.isFinite(clip.duration)) item.querySelector("small").textContent = `${formatElapsed(clip.duration)} · ${size}`;
    });
    return item;
  }));
  list.hidden = !files.length;
  document.getElementById("dropTitle").textContent = files.length ? "Choose different videos" : "Drop your videos here, or click to choose";
  document.getElementById("sourceCheck").hidden = !files.length;
  document.getElementById("sourceCheckImage").hidden = true;
  renderSummary();
}

function pastedLinks() {
  return [...new Set(document.getElementById("links").value.split(/\s+/).filter(Boolean))];
}

function setSourceMode(mode) {
  state.sourceMode = mode;
  document.querySelectorAll("#sourceMode button").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.mode === mode);
    tab.setAttribute("aria-pressed", tab.dataset.mode === mode);
  });
  const files = document.getElementById("video").files;
  document.getElementById("linkSource").hidden = mode !== "link";
  document.getElementById("dropZone").hidden = mode !== "file";
  document.getElementById("fileList").hidden = mode !== "file" || !files.length;
  if (mode === "link") document.getElementById("links").focus();
  renderSummary();
}

function bindExportSetting() {
  const field = document.getElementById("exportRoot");
  if (!field) return;
  api("/api/system/export-settings").then((data) => { field.value = data.export_root || ""; }).catch(() => {});
  document.getElementById("saveExport").addEventListener("click", () => act(async () => {
    const saved = await api("/api/system/export-settings", { method: "PUT", json: { export_root: field.value.trim() } });
    field.value = saved.export_root;
    notify("Project folder saved.");
  }));
  document.getElementById("browseExport").addEventListener("click", () => act(async () => {
    const picked = await api("/api/system/pick-folder", { method: "POST" });
    if (picked.picked) {
      field.value = picked.export_root;
      notify("Project folder saved.");
    } else {
      field.focus();
      notify("Type the folder path and press Save folder.");
    }
  }));
}

function bindResumeSetting() {
  const box = document.getElementById("autoResume");
  if (!box) return;
  api("/api/system/resume-settings").then((data) => {
    box.checked = data.auto_resume !== false;
  }).catch(() => {});
  box.addEventListener("change", () => act(async () => {
    await api("/api/system/resume-settings", { method: "PUT", json: { auto_resume: box.checked } });
  }));
}

function bindSourceCheck() {
  const button = document.getElementById("checkSource");
  if (!button) return;
  button.addEventListener("click", () => act(async () => {
    const file = document.getElementById("video").files[0];
    if (!file) {
      notify("Choose a video first.");
      return;
    }
    button.disabled = true;
    button.textContent = "Checking…";
    try {
      const body = new FormData();
      body.append("video", file);
      const result = await api("/api/source-frame", { method: "POST", body });
      const image = document.getElementById("sourceCheckImage");
      image.src = `${result.preview}?v=${Date.now()}`;
      image.hidden = false;
      document.getElementById("sourceCheckNote").textContent = result.note || "Green is the footage. Red boxes are overlay text.";
    } finally {
      button.disabled = false;
      button.textContent = "Check source frame";
    }
  }));
}

function bindCookieSetting() {
  const select = document.getElementById("cookieBrowser");
  if (!select) return;
  api("/api/system/link-settings").then((data) => {
    select.value = data.cookie_browser || "auto";
  }).catch(() => {});
  select.addEventListener("change", () => act(async () => {
    await api("/api/system/link-settings", { method: "PUT", json: { cookie_browser: select.value } });
  }));
}

function bindLinks() {
  document.getElementById("sourceMode").addEventListener("click", (event) => {
    if (event.target.dataset.mode) setSourceMode(event.target.dataset.mode);
  });
  const button = document.getElementById("updateDownloader");
  button.addEventListener("click", () => act(async () => {
    button.disabled = true;
    button.textContent = "Updating…";
    try {
      const { changed } = await api("/api/system/update-downloader", { method: "POST" });
      notify(changed ? "Updated. Close the studio and open it again to use the new version." : "The link downloader is already up to date.");
    } finally {
      button.disabled = false;
      button.textContent = "Update link downloader";
    }
  }));
}

function outputFormat() {
  return document.querySelector("input[name=format]:checked").value;
}

function renderSummary() {
  const byLink = state.sourceMode === "link";
  const count = byLink ? pastedLinks().length : document.getElementById("video").files.length;
  const languages = Object.keys(state.selected).length;
  const format = { long: "Long-form", shorts: "Shorts", both: "Long-form and Shorts" }[outputFormat()];
  document.getElementById("renderSummary").textContent = [
    count ? `${count} ${byLink ? "link" : "video"}${count > 1 ? "s" : ""}` : byLink ? "No link yet" : "No video chosen yet",
    `${languages} language${languages === 1 ? "" : "s"}`,
    format,
  ].join(" · ");
  renderTiles();
}

/** The caption tabs follow the output format. */
function syncFormat() {
  const format = outputFormat();
  const tabs = document.getElementById("captionTarget");
  tabs.querySelectorAll("button").forEach((tab) => { tab.hidden = format !== "both" && tab.dataset.target !== format; });
  setCaptionTarget(format === "both" ? state.captionTarget : format);
  paintTemplates();
  renderSummary();
}

function setCaptionTarget(target) {
  state.captionTarget = target;
  document.querySelectorAll("#captionTarget button").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.target === target);
    tab.setAttribute("aria-pressed", tab.dataset.target === target);
  });
  document.querySelector(".caption-stage").classList.toggle("long", target === "long");
  paintLooks();
}

function captionSample(style, shape) {
  const query = new URLSearchParams({
    style,
    shape,
    color: document.getElementById("captionColor").value,
    language: document.getElementById("captionLanguage").value || "en-US",
  });
  return `/api/caption-preview?${query}`;
}

async function loadLooks() {
  try {
    state.looks = (await api("/api/caption-styles")).styles;
  } catch {
    document.getElementById("captionLooks").innerHTML = `<p class="empty">Close the studio and start it again to load the caption styles.</p>`;
    return;
  }
  const root = document.getElementById("captionLooks");
  root.innerHTML = state.looks.map((look) => `
    <label class="look">
      <input type="radio" name="captionLook" value="${escapeHtml(look.name)}" />
      <video muted loop playsinline preload="metadata" aria-hidden="true"></video>
      <b>${escapeHtml(look.name)}</b><small>${escapeHtml(look.blurb)}</small>
    </label>`).join("");
  root.addEventListener("change", (event) => {
    state.captions[state.captionTarget] = event.target.value;
    paintLooks();
  });
  watchSamples("#d-captions");
  paintLooks();
}

/** Only the samples on screen play. */
function watchSamples(section) {
  const watcher = new IntersectionObserver((entries) => entries.forEach(({ target, isIntersecting }) => {
    target.dataset.seen = isIntersecting ? "1" : "";
    if (isIntersecting) playSample(target);
    else target.pause();
  }));
  document.querySelectorAll(`${section} video`).forEach((clip) => watcher.observe(clip));
}

async function loadTemplates() {
  const root = document.getElementById("templateList");
  try {
    const data = await api("/api/templates");
    state.templates = data.templates;
    bindCategories(data.categories);
  } catch {
    root.innerHTML = `<p class="empty">Close the studio and start it again to load the templates.</p>`;
    return;
  }
  const auto = `
    <label class="look auto">
      <input type="radio" name="template" value="Auto" />
      <span class="auto-mark" aria-hidden="true">Auto</span>
      <b>Auto</b><small>Looks at your footage and picks the template, with captions to match</small>
    </label>`;
  root.innerHTML = auto + state.templates.map((item) => `
    <label class="look" data-category="${escapeHtml(item.category)}">
      <input type="radio" name="template" value="${escapeHtml(item.name)}" />
      <video muted loop playsinline preload="metadata" aria-hidden="true"></video>
      <b>${escapeHtml(item.name)}</b><small>${escapeHtml(item.blurb)}</small>
    </label>`).join("");
  root.addEventListener("change", (event) => {
    state.template = event.target.value;
    const item = state.templates.find((entry) => entry.name === state.template);
    if (item) {
      // The template brings its captions. They can still be changed in the captions popup.
      state.captions = { ...item.captions };
      document.getElementById("captionColor").value = item.color;
      paintSwatches();
      paintLooks();
    }
    paintTemplates();
    renderSummary();
  });
  root.addEventListener("dblclick", () => document.getElementById("d-template").close());
  watchSamples("#d-template");
  paintTemplates();
  renderSummary();
}

function bindCategories(names) {
  const root = document.getElementById("templateTabs");
  const count = (name) => state.templates.filter((item) => name === "All" || item.category === name).length;
  root.innerHTML = ["All", ...names].map((name) => `<button type="button" data-category="${escapeHtml(name)}">${escapeHtml(name)} <small>${count(name)}</small></button>`).join("");
  root.addEventListener("click", (event) => {
    const tab = event.target.closest("button");
    if (!tab) return;
    state.category = tab.dataset.category;
    paintTemplates();
    document.querySelector("#d-template .sheet-body").scrollTop = 0;
  });
}

function paintTemplates() {
  const shape = outputFormat() === "long" ? "long" : "shorts";
  const root = document.getElementById("templateList");
  root.classList.toggle("wide", shape === "long");
  document.querySelectorAll("#templateTabs button").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.category === state.category);
    tab.setAttribute("aria-pressed", tab.dataset.category === state.category);
  });
  document.getElementById("templatePick").textContent = `Chosen: ${state.template}`;
  root.querySelectorAll(".look").forEach((card) => {
    card.hidden = state.category !== "All" && card.dataset.category && card.dataset.category !== state.category;
    const input = card.querySelector("input");
    input.checked = input.value === state.template;
    const clip = card.querySelector("video");
    if (!clip) return;
    clip.dataset.want = `/api/template-preview?${new URLSearchParams({ name: input.value, shape })}`;
    if (clip.dataset.seen) playSample(clip);
  });
}

function playSample(clip) {
  if (clip.dataset.want && clip.getAttribute("src") !== clip.dataset.want) {
    // With reduced motion the sample rests on a frame that shows the style.
    clip.src = clip.dataset.want;
    if (calm.matches) clip.currentTime = 1.75;
  }
  if (!calm.matches) clip.play().catch(() => {});
}

function paintLooks() {
  if (!state.looks.length) return;
  const long = state.captionTarget === "long";
  const chosen = state.captions[state.captionTarget];
  document.querySelectorAll("#captionLooks .look").forEach((card) => {
    const input = card.querySelector("input");
    input.checked = input.value === chosen;
    card.querySelector("video").dataset.want = captionSample(input.value, "card");
  });
  document.getElementById("captionFull").dataset.want = captionSample(chosen, long ? "long" : "shorts");
  document.getElementById("captionNote").textContent = `${chosen}, as it sits in the ${long ? "long-form" : "Shorts"} frame`;
  document.querySelectorAll("#d-captions video").forEach((clip) => { if (clip.dataset.seen) playSample(clip); });
}

function paintSwatches() {
  const color = document.getElementById("captionColor").value.toLowerCase();
  document.querySelectorAll("#swatches button").forEach((swatch) => {
    swatch.classList.toggle("active", swatch.dataset.color === color);
    swatch.setAttribute("aria-pressed", swatch.dataset.color === color);
  });
}

function bindCaptions() {
  const color = document.getElementById("captionColor");
  const root = document.getElementById("swatches");
  root.innerHTML = SWATCHES.map(([hex, name]) =>
    `<button type="button" data-color="${hex}" style="--c:${hex}" aria-label="${name}" title="${name}"></button>`).join("");
  root.addEventListener("click", (event) => {
    const hex = event.target.dataset.color;
    if (!hex) return;
    color.value = hex;
    paintSwatches();
    paintLooks();
  });
  color.addEventListener("input", paintSwatches);
  color.addEventListener("change", paintLooks);
  document.getElementById("captionLanguage").addEventListener("change", paintLooks);
  document.getElementById("captionTarget").addEventListener("click", (event) => {
    if (event.target.dataset.target) setCaptionTarget(event.target.dataset.target);
  });
  paintSwatches();
}

function syncCaptionLanguages() {
  const select = document.getElementById("captionLanguage");
  const before = select.value;
  const codes = Object.keys(state.selected);
  select.innerHTML = codes.map((code) => `<option value="${escapeHtml(code)}">${escapeHtml(languageName(code))}</option>`).join("");
  if (codes.includes(before)) select.value = before;
  if (select.value !== before) paintLooks();
}

/** The settings live in popups. The page itself only shows what is chosen. */
function bindSheets() {
  document.querySelectorAll("[data-open]").forEach((tile) => {
    tile.addEventListener("click", () => document.getElementById(tile.dataset.open).showModal());
  });
  document.querySelectorAll("dialog.sheet").forEach((sheet) => {
    sheet.addEventListener("click", (event) => {
      // A click on the dark area around the popup closes it too.
      if (event.target === sheet || event.target.closest("[data-close]")) sheet.close();
    });
    sheet.addEventListener("input", renderSummary);
    sheet.addEventListener("change", renderSummary);
    sheet.addEventListener("close", () => {
      document.getElementById("previewAudio").pause();
      renderSummary();
    });
  });
}

function loadStyles() {
  const root = document.getElementById("styleList");
  root.innerHTML = STYLES.map(([name, blurb]) => `
    <label><input type="radio" name="commentaryStyle" value="${escapeHtml(name)}" /><b>${escapeHtml(name)}</b><small>${escapeHtml(blurb)}</small></label>`).join("");
  root.addEventListener("change", (event) => { state.style = event.target.value; });
  paintStyles();
}

function paintStyles() {
  document.querySelectorAll("#styleList input").forEach((input) => { input.checked = input.value === state.style; });
}

function setTile(id, value, note) {
  document.getElementById(id).textContent = value;
  document.getElementById(`${id}Note`).textContent = note;
}

function renderTiles() {
  const field = (id) => document.getElementById(id);
  const template = state.templates.find((item) => item.name === state.template);
  const auto = state.template === "Auto";
  setTile("tileTemplate", state.template, auto ? "Picked for each video" : template?.category || "");
  const format = outputFormat();
  const looks = format === "both" ? [state.captions.shorts, state.captions.long] : [state.captions[format]];
  setTile("tileCaptions", auto ? "From the template" : looks[0], auto ? "They match the template" : looks[1] && looks[1] !== looks[0] ? `Long-form: ${looks[1]}` : "All formats");
  const codes = Object.keys(state.selected);
  const names = codes.map((code) => state.catalog?.languages.find((item) => item.code === code)?.language_name || code);
  const voice = (state.catalog?.voices[codes[0]] || []).find((item) => item.id === state.voices[codes[0]]);
  setTile("tileVoices", names.slice(0, 3).join(", ") + (names.length > 3 ? ` +${names.length - 3}` : "") || "None chosen",
    codes.length > 1 ? `${codes.length} voices, speed ${speedText(field("voiceSpeed").value)}` : `${voice?.label || "No voice"}, speed ${speedText(field("voiceSpeed").value)}`);
  setTile("tileScript", state.style, field("reviewScript").checked ? "You review it first" : "Written and recorded in one go");
  const extras = [
    field("vary").checked && "Every video different", field("notes").checked && "Facts on screen", field("watermark").value.trim() && "Channel name",
    field("credit").value.trim() && "Credit", field("music").files.length && "Music", field("draft").checked && "Fast draft",
    field("replaceOld").checked && "Old layout removed",
  ].filter(Boolean);
  setTile("tileEditing", extras[0] || "Standard", extras.slice(1).join(", ") || "Sound, color, headline, output");
}

function readOptions() {
  const languages = Object.keys(state.selected);
  if (!languages.length) {
    notify("Pick at least one language.");
    return null;
  }
  const voices = {};
  languages.forEach((code) => {
    voices[code] = state.voices[code] || document.querySelector(`select[data-voice-for="${code}"]`)?.value;
  });
  return {
    output_format: document.querySelector("input[name=format]:checked").value,
    languages,
    voices,
    style: state.style,
    caption_style: state.captions.long,
    caption_style_shorts: state.captions.shorts,
    template: state.template,
    replace_old_captions: document.getElementById("replaceOld").checked,
    remove_vocals: document.getElementById("removeVocals").checked,
    duck_ambient: document.getElementById("duck").checked,
    enable_vision: document.getElementById("vision").checked,
    cinematic_color: document.getElementById("cinematicColor").checked,
    transition_sfx: document.getElementById("transitionSfx").checked,
    review_script: document.getElementById("reviewScript").checked,
    reframe: document.getElementById("reframe").value,
    fps: Number(document.getElementById("fps").value),
    draft: document.getElementById("draft").checked,
    make_thumbnails: document.getElementById("thumbnails").checked,
    voice_speed: Number(document.getElementById("voiceSpeed").value),
    caption_color: document.getElementById("captionColor").value,
    source_rights: document.getElementById("sourceRights").value.trim(),
    script_quality: document.getElementById("scriptQuality").value,
    voice_mood: document.getElementById("voiceMood").value,
    vary: document.getElementById("vary").checked,
    marker: document.getElementById("marker").value,
    headline: document.getElementById("headline").value,
    layout: document.getElementById("layout").value,
    notes: document.getElementById("notes").checked,
    credit: document.getElementById("credit").value.trim(),
    watermark: document.getElementById("watermark").value.trim(),
    voice_note: document.getElementById("voiceNote").checked,
    export_folder: document.getElementById("jobExport").value.trim(),
    brief: {
      channel_notes: document.getElementById("channelNotes").value.trim(),
      banned_phrases: splitClean(document.getElementById("bannedPhrases").value, "\n"),
      example_scripts: splitClean(document.getElementById("exampleScripts").value, /^---+\s*$/m),
    },
  };
}

function splitClean(text, separator) {
  return text.split(separator).map((part) => part.trim()).filter(Boolean);
}

function applyOptions(options) {
  const checks = {
    removeVocals: "remove_vocals", duck: "duck_ambient", vision: "enable_vision", cinematicColor: "cinematic_color",
    transitionSfx: "transition_sfx", reviewScript: "review_script", draft: "draft", thumbnails: "make_thumbnails",
    replaceOld: "replace_old_captions", vary: "vary", notes: "notes", voiceNote: "voice_note",
  };
  const values = {
    reframe: "reframe", fps: "fps", captionColor: "caption_color", sourceRights: "source_rights", voiceMood: "voice_mood",
    scriptQuality: "script_quality", marker: "marker", headline: "headline", layout: "layout", credit: "credit", watermark: "watermark",
  };
  Object.entries(checks).forEach(([id, key]) => { document.getElementById(id).checked = Boolean(options[key]); });
  Object.entries(values).forEach(([id, key]) => { document.getElementById(id).value = options[key] ?? ""; });
  document.getElementById("voiceSpeed").value = options.voice_speed ?? 1;
  document.getElementById("voiceSpeedLabel").textContent = speedText(options.voice_speed ?? 1);
  document.getElementById("captionColor").value = (options.caption_color || "#ffd700").toLowerCase();
  state.captions = {
    long: options.caption_style || "Documentary Clean",
    shorts: options.caption_style_shorts || "Bold Word-Highlight Karaoke",
  };
  state.template = options.template || "Classic";
  state.style = options.style || "Documentary";
  paintStyles();
  const format = document.querySelector(`input[name=format][value="${options.output_format}"]`);
  if (format) format.checked = true;
  const brief = options.brief || {};
  document.getElementById("channelNotes").value = brief.channel_notes || "";
  document.getElementById("bannedPhrases").value = (brief.banned_phrases || []).join("\n");
  document.getElementById("exampleScripts").value = (brief.example_scripts || []).join("\n---\n");
  state.selected = Object.fromEntries((options.languages || []).map((code) => [code, true]));
  state.voices = { ...state.voices, ...(options.voices || {}) };
  renderLanguages(state.catalog);
  syncFormat();
  paintSwatches();
  paintLooks();
}

function bindPresets() {
  const select = document.getElementById("presetSelect");
  select.addEventListener("change", () => {
    const preset = state.presets.find((item) => item.name === select.value);
    document.getElementById("presetDelete").hidden = !preset;
    if (preset) applyOptions(preset.options);
  });
  document.getElementById("presetSave").addEventListener("click", async () => {
    const options = readOptions();
    if (!options) return;
    const name = await ask("Name this channel preset", { value: select.value, ok: "Save" });
    if (!name) return;
    await act(async () => {
      await api("/api/presets", { method: "PUT", json: { name, options } });
      await loadPresets(name);
    });
  });
  document.getElementById("presetDelete").addEventListener("click", async () => {
    if (!select.value || !(await ask(`Delete the preset "${select.value}"?`, { ok: "Delete" }))) return;
    await act(async () => {
      await api(`/api/presets/${encodeURIComponent(select.value)}`, { method: "DELETE" });
      await loadPresets();
    });
  });
}

async function loadPresets(selected = "") {
  state.presets = (await api("/api/presets")).presets;
  const select = document.getElementById("presetSelect");
  select.innerHTML = `<option value="">No preset</option>` + state.presets
    .map((item) => `<option value="${escapeHtml(item.name)}">${escapeHtml(item.name)}</option>`).join("");
  select.value = selected;
  document.getElementById("presetDelete").hidden = !select.value;
}

async function act(work) {
  try {
    return await work();
  } catch (err) {
    notify(err.message);
    return undefined;
  }
}

async function onSubmit(event) {
  event.preventDefault();
  const byLink = state.sourceMode === "link";
  const videos = byLink ? pastedLinks() : [...document.getElementById("video").files];
  if (!videos.length) {
    notify(byLink ? "Paste at least one video link." : "Choose at least one source video.");
    return;
  }
  const options = readOptions();
  if (!options) return;
  const music = document.getElementById("music").files[0];
  const btn = document.getElementById("submitBtn");
  const label = btn.textContent;
  btn.disabled = true;
  let first = null;
  const failed = [];
  for (const [index, video] of videos.entries()) {
    if (videos.length > 1) btn.textContent = `${byLink ? "Adding" : "Uploading"} ${index + 1} of ${videos.length}…`;
    const body = new FormData();
    body.append(byLink ? "link" : "video", video);
    body.append("options_json", JSON.stringify(options));
    if (music) body.append("music", music);
    try {
      const job = await api("/api/jobs", { method: "POST", body });
      if (!first) {
        first = job;
        clearOutputs();
        watchJob(job.id);
      }
    } catch (err) {
      failed.push(byLink ? err.message : `${video.name}: ${err.message}`);
    }
  }
  btn.disabled = false;
  btn.textContent = label;
  if (byLink && !failed.length) document.getElementById("links").value = "";
  renderSummary();
  await refreshHistory();
  if (failed.length) notify(failed.join("\n"));
}

async function refreshHistory() {
  renderHistory((await api("/api/jobs")).jobs || []);
}

function clearOutputs() {
  document.querySelectorAll("#outputs .export-card").forEach((card) => card.remove());
  closeEditor();
}

function renderActions(job) {
  const root = document.getElementById("jobActions");
  const active = ACTIVE.includes(job.status);
  const actions = [];
  if (active) actions.push(["pause", "Pause"], ["cancel", "Cancel"]);
  if (job.status === "review") actions.push(["edit", "Review script"], ["approve", "Approve and record"]);
  if (job.status === "waiting") actions.push(["file", "Use a file from this PC"], ["retry", "Try now"]);
  if (job.status === "failed" && job.source_url && !job.source_path) actions.push(["file", "Use a file from this PC"]);
  if (["failed", "cancelled", "interrupted", "paused"].includes(job.status)) actions.push(["resume", "Resume"]);
  const started = !job.source_url || job.source_path;
  if (started && ["completed", "failed", "cancelled", "interrupted", "paused"].includes(job.status)) actions.push(["edit", "Edit script"]);
  if (!active && started) actions.push(["rewrite", "Write a new script"]);
  if (job.project_dir || job.status === "completed") actions.push(["folder", "Open folder"]);
  if (!active) actions.push(["delete", "Delete job"]);
  const signature = job.id + actions.map(([name]) => name).join();
  if (root.dataset.signature === signature) return;
  root.dataset.signature = signature;
  root.innerHTML = actions
    .map(([name, text]) => `<button type="button" class="${name === actions[0][0] && ["approve", "retry", "file", "resume"].includes(name) || name === "approve" ? "" : name === "delete" ? "ghost danger" : "ghost"}" data-action="${name}">${text}</button>`).join("");
  root.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => act(() => jobAction(job.id, button.dataset.action)));
  });
}

async function jobAction(jobId, action) {
  if (action === "folder") {
    const opened = await api(`/api/jobs/${jobId}/open-folder`, { method: "POST" });
    notify(opened.path || "Folder opened");
    return;
  }
  if (action === "edit") return openEditor(jobId);
  if (action === "file") return useFile(jobId);
  if (action === "delete") {
    if (!(await ask("Delete this job, its uploaded source copy and its working files? Exported videos stay in the export folder.", { ok: "Delete" }))) return;
    await api(`/api/jobs/${jobId}`, { method: "DELETE" });
    clearOutputs();
    document.getElementById("jobLive").hidden = true;
    document.getElementById("jobEmpty").hidden = false;
    return refreshHistory();
  }
  if (action === "approve" && state.editorJob === jobId) await saveEditor();
  if (action === "rewrite" && !(await ask("Replace the current script with a new one?", { ok: "Replace" }))) return;
  const paths = { cancel: "cancel", pause: "pause", resume: "resume", approve: "approve", retry: "retry", rewrite: "retry?new_script=true" };
  await api(`/api/jobs/${jobId}/${paths[action]}`, { method: "POST" });
  if (action !== "cancel" && action !== "pause") {
    clearOutputs();
    watchJob(jobId);
  }
}

/** Continue a job whose link did not work with a file. */
function useFile(jobId) {
  const picker = document.getElementById("jobFile");
  picker.value = "";
  picker.onchange = () => act(async () => {
    if (!picker.files[0]) return;
    const body = new FormData();
    body.append("video", picker.files[0]);
    document.getElementById("jobMessage").textContent = "Copying your file…";
    await api(`/api/jobs/${jobId}/source`, { method: "POST", body });
    clearOutputs();
    watchJob(jobId);
  });
  picker.click();
}

/** A waiting job starts again by itself, so the page looks for that. */
setInterval(async () => {
  if (state.jobStatus !== "waiting") return;
  try {
    const job = await api(`/api/jobs/${state.jobId}`);
    if (ACTIVE.includes(job.status)) watchJob(job.id);
    else if (job.status !== "waiting") paintJob(job);
  } catch { /* The next look tries again. */ }
}, 15_000);

function closeEditor() {
  state.editorJob = null;
  state.editorDirty = false;
  const root = document.getElementById("scriptEditor");
  if (root.open) root.close();
  root.innerHTML = "";
}

async function openEditor(jobId) {
  const { scripts, voice_speed: speed } = await api(`/api/jobs/${jobId}/scripts`);
  const entries = Object.entries(scripts);
  if (!entries.length) throw new Error("There is no script yet.");
  state.editorJob = jobId;
  const root = document.getElementById("scriptEditor");
  state.editorDirty = false;
  if (!root.open) root.showModal();
  root.innerHTML = entries.map(([code, script]) => {
    const lang = state.catalog.languages.find((item) => item.code === code || item.iso === code);
    const hooks = (script.hook_options || []).map((hook) =>
      `<button type="button" class="hook-option" dir="auto">${escapeHtml(hook)}</button>`).join("");
    const lines = script.lines.map((line) => `
      <label class="script-line">
        <span>${line.role === "hook" ? "Hook" : line.role === "payoff" ? "Ending" : `${formatElapsed(line.source_start)} to ${formatElapsed(line.source_end)}`}</span>
        <textarea rows="2" dir="auto" data-role="${line.role}">${escapeHtml(line.text)}</textarea>
        ${line.problems.length ? `<small class="problem">${escapeHtml(line.problems.join(", "))}</small>` : ""}
      </label>`).join("");
    return `
      <article data-script="${escapeHtml(code)}">
        <h3>${escapeHtml(lang?.label || code)} script</h3>
        <label>Title <input type="text" dir="auto" data-field="title" value="${escapeHtml(script.title)}" /></label>
        ${hooks ? `<p class="meta">Hook choices. Click one to use it.</p><div class="hooks">${hooks}</div>` : ""}
        ${lines}
        <fieldset class="thumb-texts"><legend>Thumbnail words, one for each design</legend>${[0, 1, 2].map((slot) =>
          `<input type="text" dir="auto" maxlength="40" data-thumb aria-label="Thumbnail ${slot + 1}" value="${escapeHtml((script.thumbnail_texts || [])[slot] || "")}" />`).join("")}</fieldset>
        <label>Description <textarea rows="3" dir="auto" data-field="description">${escapeHtml(script.description)}</textarea></label>
        <label>Tags, separated by commas <input type="text" dir="auto" data-field="tags" value="${escapeHtml(script.tags.join(", "))}" /></label>
      </article>`;
  }).join("") + `<label class="speed">Voice speed <output>${speedText(speed)}</output><input type="range" data-field="speed" min="0.75" max="1.5" step="0.05" value="${speed}" /></label><div class="job-actions editor-actions"><button type="button" data-editor="render">Save and render</button><button type="button" class="ghost" data-editor="save">Save script</button><button type="button" class="ghost" data-editor="close">Close</button></div>`;
  bindSpeed(root.querySelector('[data-field="speed"]'), root.querySelector(".speed output"));
  root.querySelectorAll(".hook-option").forEach((button) => {
    button.addEventListener("click", () => {
      const box = button.closest("article").querySelector('textarea[data-role="hook"]');
      if (box) {
        box.value = button.textContent;
        state.editorDirty = true;
      }
    });
  });
  root.querySelector('[data-editor="save"]').addEventListener("click", () => act(async () => {
    await saveEditor();
    await openEditor(jobId);
  }));
  root.querySelector('[data-editor="render"]').addEventListener("click", () => act(async () => {
    await saveEditor();
    const job = await api(`/api/jobs/${jobId}`);
    await api(`/api/jobs/${jobId}/${job.status === "review" ? "approve" : "retry"}`, { method: "POST" });
    clearOutputs();
    watchJob(jobId);
  }));
  root.querySelector('[data-editor="close"]').addEventListener("click", leaveEditor);
}

async function leaveEditor() {
  if (state.editorDirty && !(await ask("Close without saving your changes?", { ok: "Close" }))) return;
  closeEditor();
}

async function saveEditor() {
  for (const article of document.querySelectorAll("#scriptEditor article")) {
    const field = (name) => article.querySelector(`[data-field="${name}"]`).value.trim();
    await api(`/api/jobs/${state.editorJob}/scripts/${article.dataset.script}`, {
      method: "PUT",
      json: {
        title: field("title"),
        description: field("description"),
        tags: splitClean(field("tags"), ","),
        thumbnail_texts: [...article.querySelectorAll("[data-thumb]")].map((box) => box.value.trim()).filter(Boolean),
        voice_speed: Number(document.querySelector('#scriptEditor [data-field="speed"]').value),
        lines: [...article.querySelectorAll("textarea[data-role]")].map((box) => box.value),
      },
    });
  }
}

const TIMING_LABELS = {
  download: "Download",   analysis: "Analyze", vision: "Vision", script: "Script", voice: "Voice", master: "Master", align: "Caption timing",
  render: "Render", thumbnails: "Thumbnails",
};

function renderNotes(job) {
  const warnings = document.getElementById("jobWarnings");
  warnings.hidden = !(job.warnings || []).length;
  warnings.innerHTML = (job.warnings || []).map((item) => `<li>${escapeHtml(item)}</li>`).join("");
  document.getElementById("jobTimings").textContent = Object.entries(job.timings || {})
    .map(([name, seconds]) => `${TIMING_LABELS[name] || name} ${seconds < 10 ? seconds.toFixed(1) : Math.round(seconds)}s`).join(" · ");
}

function watchJob(jobId) {
  state.jobId = jobId;
  state.jobStartedAt = Date.now();
  document.getElementById("jobEmpty").hidden = true;
  document.getElementById("jobLive").hidden = false;
  if (state.source) state.source.close();
  state.source = new EventSource(`/api/jobs/${jobId}/events`);
  state.source.onmessage = (event) => {
    const job = JSON.parse(event.data);
    paintJob(job);
    if (!ACTIVE.includes(job.status)) {
      state.source.close();
      if (job.status === "completed") paintOutputs(job);
      if (job.status === "review") act(() => openEditor(job.id));
      refreshHistory();
    }
  };
}

function stageGroup(stage) {
  if (stage === "master") return "voice";
  if (stage === "done") return "render";
  if (stage === "clean") return "commentary";
  return stage;
}

function formatElapsed(seconds) {
  const total = Math.max(0, Math.floor(seconds || 0));
  const mins = Math.floor(total / 60);
  const secs = String(total % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

function paintJob(job) {
  state.jobId = job.id;
  state.jobStatus = job.status;
  document.getElementById("jobName").textContent = job.source_name || "Video";
  const pct = Math.round((job.progress || 0) * 100);
  document.getElementById("meterFill").style.transform = `scaleX(${pct / 100})`;
  document.getElementById("meter").setAttribute("aria-valuenow", pct);
  document.getElementById("progressPct").textContent = `${pct}%`;
  const status = document.getElementById("stageLabel");
  status.textContent = STATUS[job.status] || job.status;
  status.className = `status ${job.status}`;
  document.getElementById("jobMessage").textContent = job.message || "";
  const detect = document.getElementById("jobDetect");
  detect.hidden = true;
  if (job.id) {
    fetch(`/api/jobs/${job.id}/detect`).then((response) => {
      if (!response.ok) return;
      detect.src = `/api/jobs/${job.id}/detect?v=${Math.round(job.updated_at || 0)}`;
      detect.hidden = false;
    }).catch(() => {});
  }
  renderActions(job);
  renderNotes(job);
  const engineHit = [...(job.logs || [])].reverse().find((line) => /engine=/.test(line));
  document.getElementById("engineBadge").textContent = engineHit
    ? engineHit.split("engine=")[1].split(" ")[0]
    : "not used yet";
  if (!state.jobStartedAt) state.jobStartedAt = (job.created_at || Date.now() / 1000) * 1000;
  const tick = () => {
    const end = !ACTIVE.includes(job.status) ? (job.updated_at || Date.now() / 1000) * 1000 : Date.now();
    document.getElementById("elapsedTimer").textContent = formatElapsed((end - state.jobStartedAt) / 1000);
  };
  tick();
  if (state.elapsedTimer) clearInterval(state.elapsedTimer);
  if (job.status === "queued" || job.status === "running") {
    state.elapsedTimer = setInterval(tick, 500);
  }
  const logBox = document.getElementById("logBox");
  logBox.textContent = (job.logs || []).join("\n");
  logBox.scrollTop = logBox.scrollHeight;
  const order = [...(job.source_url ? ["download"] : []), "analysis", "commentary", "voice", "render"];
  const current = order.indexOf(stageGroup(job.stage));
  document.querySelectorAll("#stageList li").forEach((li) => {
    const idx = order.indexOf(li.dataset.stage);
    li.hidden = idx < 0;
    const done = job.status === "completed" || (current > idx && idx >= 0);
    li.classList.toggle("active", li.dataset.stage === stageGroup(job.stage) && job.status !== "completed");
    li.classList.toggle("done", done);
    li.querySelector("span").textContent = done ? "✓" : String(idx + 1);
  });
}

function languageName(code) {
  const lang = state.catalog.languages.find((item) => item.code === code || item.iso === code);
  return lang?.label || code;
}

function exportFolder(item) {
  const file = item.long || item.shorts || item.metadata || "";
  return file.replace(/[/\\][^/\\]+$/, "") || file;
}

function uploadCheck(item) {
  if (!item.check?.length) return "";
  const made = [item.template && `${item.template} template`, item.shape && `story: ${item.shape.toLowerCase()}`].filter(Boolean).join(", ");
  return `<div class="check-list"><h4>Before you upload</h4><ul>${item.check.map((point) =>
    `<li class="${point.ok ? "ok" : "look-at"}">${escapeHtml(point.text)}</li>`).join("")}</ul>
    ${made ? `<p class="meta">${escapeHtml(made)}</p>` : ""}</div>`;
}

function paintOutputs(job) {
  const root = document.getElementById("outputs");
  root.querySelectorAll(".export-card").forEach((card) => card.remove());
  const empty = document.getElementById("exportsEmpty");
  if (empty) empty.hidden = true;
  const langs = job.outputs?.languages || {};
  const html = Object.entries(langs).map(([lang, item]) => {
    const long = item.long ? `<video controls src="/media/${job.id}/${lang}/long_16x9.mp4?v=${Math.round(job.updated_at)}"></video><a class="download" href="/media/${job.id}/${lang}/long_16x9.mp4" download>Download 16:9</a>` : "";
    const shorts = item.shorts ? `<video controls src="/media/${job.id}/${lang}/short_9x16.mp4?v=${Math.round(job.updated_at)}"></video><a class="download" href="/media/${job.id}/${lang}/short_9x16.mp4" download>Download 9:16</a>` : "";
    const thumbs = (shape) => {
      const names = (item.thumbnails || []).map((path) => path.split(/[/\\]/).pop());
      // Older jobs have one 16:9 set without a format in the name.
      const own = names.filter((name) => (shape === "shorts" ? name.includes("_shorts_") : !name.includes("_shorts_")));
      if (!own.length) return "";
      return `<p class="meta">Thumbnails. Click one to download it.</p><div class="thumbs">${own.map((name, index) =>
        `<a href="/media/${job.id}/${lang}/${name}" download><img src="/media/${job.id}/${lang}/${name}?v=${Math.round(job.updated_at)}" alt="${shape === "shorts" ? "Shorts" : "Long-form"} thumbnail ${index + 1}" /></a>`).join("")}</div>`;
    };
    const tags = escapeHtml((item.tags || []).join(", "));
    return `
      <article class="export-card">
        <h3>${escapeHtml(item.title || "Untitled")}</h3>
        ${long}${thumbs("long")}${shorts}${thumbs("shorts")}
        <p class="meta">${escapeHtml(languageName(lang))}</p>
        <p class="meta" dir="auto">${escapeHtml(item.description || "")}</p>
        <p class="meta">Tags: ${tags}</p>
        ${uploadBlock(job.id, lang, item.upload)}
        ${uploadCheck(item)}
        <p class="path">${escapeHtml(job.project_dir || exportFolder(item))}</p>
      </article>
    `;
  }).join("");
  root.insertAdjacentHTML("beforeend", html);
  root.querySelectorAll("[data-copy]").forEach((button) => {
    button.addEventListener("click", () => act(async () => {
      const block = button.closest(".upload-meta");
      const text = [...block.querySelectorAll("textarea, input")].map((field) => field.value.trim()).filter(Boolean).join("\n\n");
      await navigator.clipboard.writeText(text);
      notify("Copied.");
    }));
  });
  root.querySelectorAll("[data-save-meta]").forEach((button) => {
    button.addEventListener("click", () => act(() => saveUpload(job.id, button.dataset.saveMeta, button.closest("article"))));
  });
  root.querySelectorAll("[data-regen-meta]").forEach((button) => {
    button.addEventListener("click", () => act(async () => {
      await api(`/api/jobs/${job.id}/metadata/${button.dataset.regenMeta}/regenerate`, { method: "POST" });
      const fresh = await api(`/api/jobs/${job.id}`);
      paintOutputs(fresh);
    }));
  });
}

function uploadBlock(jobId, lang, upload) {
  if (!upload) return "";
  const shorts = upload.shorts ? `<label>Shorts caption<textarea data-shorts-caption dir="auto">${escapeHtml(upload.shorts.caption || "")}</textarea></label>` : "";
  const long = upload.long ? `<label>Long title<input data-long-title value="${escapeHtml(upload.long.title || "")}" /></label>
    <label>Long description<textarea data-long-description dir="auto">${escapeHtml(upload.long.description || "")}</textarea></label>
    <label>Long tags<input data-long-tags value="${escapeHtml(upload.long.tags || "")}" /></label>` : "";
  return `<div class="upload-meta"><h4>Upload text</h4>${shorts}${long}
    <div class="job-actions">
      <button type="button" class="ghost" data-copy>Copy</button>
      <button type="button" class="ghost" data-save-meta="${escapeHtml(lang)}">Save text</button>
      <button type="button" class="ghost" data-regen-meta="${escapeHtml(lang)}">Regenerate</button>
    </div></div>`;
}

async function saveUpload(jobId, lang, card) {
  const payload = { language: lang };
  const caption = card.querySelector("[data-shorts-caption]");
  if (caption) payload.shorts = { caption: caption.value, hashtags: (caption.value.match(/#[^\s#]+/g) || []) };
  const title = card.querySelector("[data-long-title]");
  if (title) payload.long = {
    title: title.value,
    description: card.querySelector("[data-long-description]").value,
    tags: card.querySelector("[data-long-tags]").value,
    hashtags: [],
  };
  await api(`/api/jobs/${jobId}/metadata/${lang}`, { method: "PUT", json: payload });
  notify("Upload text saved.");
}

boot();
