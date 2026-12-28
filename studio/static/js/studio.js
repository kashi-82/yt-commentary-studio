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
};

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
  renderLanguages(catalog);
  bindForm();
  bindCatalogTools();
  bindUpdateButton();
  bindPresets();
  await loadPresets();
  await restoreJobs();
}

async function restoreJobs() {
  const data = await fetch("/api/jobs").then((r) => r.json());
  const jobs = data.jobs || [];
  renderHistory(jobs);
  if (!jobs.length) return;
  const latest = jobs[0];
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
    const langs = Object.keys(job.outputs?.languages || {}).join(", ") || "—";
    return `<button type="button" class="history-item" data-job="${job.id}">${escapeHtml(job.source_name || "video")} · ${escapeHtml(job.status)} · ${escapeHtml(langs)} · ${job.id}</button>`;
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
  const gpu = health.gpu ? `${health.gpu.name} · ${Math.round(health.gpu.memory_total_mb)} MB` : "No NVIDIA GPU detected";
  const encoder = health.encoder?.name || "unknown encoder";
  document.getElementById("hwCard").innerHTML = `
    <strong>This machine</strong>
    ${gpu}<br />
    Encoder: ${encoder}<br />
    Ollama: ${health.ollama ? "online" : "offline — fallback scripts"}<br />
    Whisper: ${health.faster_whisper ? "ready" : "not installed"} · Kokoro: ${health.kokoro_model ? "ready" : "Edge / fallback"}<br />
    VRAM rule: one model at a time (${health.vram_budget_mb} MB budget)
  `;
}

function renderRevision(revision) {
  const label = document.getElementById("revisionLabel");
  if (!revision) {
    label.textContent = "Branch unknown";
    return;
  }
  label.textContent = `${revision.branch || "unknown"} · ${revision.commit || "unknown"}`;
}

function bindUpdateButton() {
  document.getElementById("updateBtn").addEventListener("click", checkOrUpdate);
}

async function checkOrUpdate() {
  const button = document.getElementById("updateBtn");
  button.disabled = true;
  button.textContent = "Checking…";
  try {
    const status = await fetch("/api/system/update-status").then((r) => r.json());
    renderRevision(status);
    if (!status.update_available) {
      button.textContent = "Up to date";
      setTimeout(() => {
        button.textContent = "Check / Update";
        button.disabled = false;
      }, 1600);
      return;
    }
    button.textContent = "Updating…";
    const result = await fetch("/api/system/update", { method: "POST" }).then(async (r) => {
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "Update failed");
      return data;
    });
    renderRevision(result.after || status);
    if (result.restart_required) {
      button.textContent = "Restarting…";
      await fetch("/api/system/restart", { method: "POST" });
      setTimeout(() => window.location.reload(), 1800);
      return;
    }
    button.textContent = "Updated";
  } catch (err) {
    alert(err.message);
    button.textContent = "Check / Update";
  } finally {
    if (button.textContent !== "Restarting…") button.disabled = false;
  }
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
    `${counts.languages || catalog.languages.length} languages · ${counts.voices || 0} voices · ${counts.kokoro || 0} Kokoro · ${counts.edge || 0} Edge`;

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
    ["ultra", "🔥 Top Realistic & Premium"],
    ["recommended", "⭐ Top Pick"],
    ["standard", "All Voices"],
  ];
  return groups.map(([tier, title]) => {
    const items = voices.filter((voice) => voice.tier === tier);
    if (!items.length) return "";
    return `<optgroup label="${escapeHtml(title)}">${items.map((voice) => `<option value="${escapeHtml(voice.id)}">${escapeHtml(voice.display_label || voice.label)}</option>`).join("")}</optgroup>`;
  }).join("");
}

function renderSelectedVoices(catalog) {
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
    const selectedVoice = voices.find((voice) => voice.id === current);
    const tierNote = selectedVoice?.badge
      ? `${selectedVoice.badge} ${selectedVoice.tier === "ultra" ? "Ultra-Realistic" : "Top Pick"}`
      : "Standard voice";
    const options = voices.length
      ? groupedVoiceOptions(voices)
      : `<option value="">No matching voices</option>`;
    return `
      <article class="voice-card">
        <header><strong>${escapeHtml(lang.label)}</strong><span class="voice-tier">${escapeHtml(tierNote)}</span></header>
        <p class="legend">🔥 Ultra-Realistic · ⭐ Top Pick</p>
        <div class="gender-pills compact" data-gender-pills-for="${escapeHtml(code)}">
          <button type="button" class="gender-pill${filters.gender === "" ? " active" : ""}" data-gender="">All</button>
          <button type="button" class="gender-pill${filters.gender === "male" ? " active" : ""}" data-gender="male">Male</button>
          <button type="button" class="gender-pill${filters.gender === "female" ? " active" : ""}" data-gender="female">Female</button>
        </div>
        <div class="voice-actions">
          <select data-voice-for="${escapeHtml(code)}">${options}</select>
          <button type="button" class="preview-btn" data-preview-for="${escapeHtml(code)}" ${current ? "" : "disabled"}>Preview</button>
        </div>
      </article>
    `;
  }).join("");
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
  root.querySelectorAll("[data-gender-pills-for] .gender-pill").forEach((pill) => {
    pill.addEventListener("click", () => setGenderFilter(pill.dataset.gender || ""));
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
      body: JSON.stringify({ language, voice_id: voiceId, speed: Number(document.getElementById("voiceSpeed").value) }),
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
    alert(err.message);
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
  drop.addEventListener("dragover", (e) => e.preventDefault());
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer.files[0]) {
      video.files = e.dataTransfer.files;
      showFiles(video.files);
    }
  });
  document.getElementById("jobForm").addEventListener("submit", onSubmit);
}

function showFiles(files) {
  const names = [...files].map((file) => file.name);
  document.getElementById("fileName").textContent =
    names.length > 1 ? `${names.length} videos: ${names.join(", ")}` : names[0] || "MP4, MOV, MKV, WEBM";
}

function readOptions() {
  const languages = Object.keys(state.selected);
  if (!languages.length) {
    alert("Pick at least one language.");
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
    style: document.getElementById("style").value,
    caption_style: document.getElementById("caption").value,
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
  };
  const values = {
    style: "style", caption: "caption_style", reframe: "reframe", fps: "fps", captionColor: "caption_color",
    sourceRights: "source_rights",
  };
  Object.entries(checks).forEach(([id, key]) => { document.getElementById(id).checked = Boolean(options[key]); });
  Object.entries(values).forEach(([id, key]) => { document.getElementById(id).value = options[key] ?? ""; });
  document.getElementById("voiceSpeed").value = options.voice_speed ?? 1;
  document.getElementById("voiceSpeedLabel").textContent = speedText(options.voice_speed ?? 1);
  document.getElementById("captionColor").value = (options.caption_color || "#ffd700").toLowerCase();
  const format = document.querySelector(`input[name=format][value="${options.output_format}"]`);
  if (format) format.checked = true;
  const brief = options.brief || {};
  document.getElementById("channelNotes").value = brief.channel_notes || "";
  document.getElementById("bannedPhrases").value = (brief.banned_phrases || []).join("\n");
  document.getElementById("exampleScripts").value = (brief.example_scripts || []).join("\n---\n");
  state.selected = Object.fromEntries((options.languages || []).map((code) => [code, true]));
  state.voices = { ...state.voices, ...(options.voices || {}) };
  renderLanguages(state.catalog);
}

function bindPresets() {
  const select = document.getElementById("presetSelect");
  select.addEventListener("change", () => {
    const preset = state.presets.find((item) => item.name === select.value);
    document.getElementById("presetDelete").disabled = !preset;
    if (preset) applyOptions(preset.options);
  });
  document.getElementById("presetSave").addEventListener("click", async () => {
    const options = readOptions();
    if (!options) return;
    const name = (prompt("Name this channel preset", select.value) || "").trim();
    if (!name) return;
    await act(async () => {
      await api("/api/presets", { method: "PUT", json: { name, options } });
      await loadPresets(name);
    });
  });
  document.getElementById("presetDelete").addEventListener("click", async () => {
    if (!select.value || !confirm(`Delete the preset "${select.value}"?`)) return;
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
  document.getElementById("presetDelete").disabled = !select.value;
}

async function act(work) {
  try {
    return await work();
  } catch (err) {
    alert(err.message);
    return undefined;
  }
}

async function onSubmit(event) {
  event.preventDefault();
  const videos = [...document.getElementById("video").files];
  if (!videos.length) {
    alert("Choose at least one source video.");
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
    if (videos.length > 1) btn.textContent = `Uploading ${index + 1} of ${videos.length}…`;
    const body = new FormData();
    body.append("video", video);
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
      failed.push(`${video.name}: ${err.message}`);
    }
  }
  btn.disabled = false;
  btn.textContent = label;
  await refreshHistory();
  if (failed.length) alert(failed.join("\n"));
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
  if (active) actions.push(["cancel", "Cancel"]);
  if (job.status === "review") actions.push(["edit", "Review script"], ["approve", "Approve and record"]);
  if (["failed", "cancelled"].includes(job.status)) actions.push(["retry", "Continue where it stopped"]);
  if (["completed", "failed", "cancelled"].includes(job.status)) actions.push(["edit", "Edit script"]);
  if (!active) actions.push(["rewrite", "Write a new script"], ["delete", "Delete job"]);
  const signature = job.id + actions.map(([name]) => name).join();
  if (root.dataset.signature === signature) return;
  root.dataset.signature = signature;
  root.innerHTML = actions
    .map(([name, text]) => `<button type="button" class="${name === "approve" || name === "retry" ? "" : "ghost"}" data-action="${name}">${text}</button>`).join("");
  root.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => act(() => jobAction(job.id, button.dataset.action)));
  });
}

async function jobAction(jobId, action) {
  if (action === "edit") return openEditor(jobId);
  if (action === "delete") {
    if (!confirm("Delete this job, its uploaded source copy and its working files? Exported videos stay in the export folder.")) return;
    await api(`/api/jobs/${jobId}`, { method: "DELETE" });
    clearOutputs();
    document.getElementById("jobLive").hidden = true;
    document.getElementById("jobEmpty").hidden = false;
    return refreshHistory();
  }
  if (action === "approve" && state.editorJob === jobId) await saveEditor();
  if (action === "rewrite" && !confirm("Replace the current script with a new one?")) return;
  const paths = { cancel: "cancel", approve: "approve", retry: "retry", rewrite: "retry?new_script=true" };
  await api(`/api/jobs/${jobId}/${paths[action]}`, { method: "POST" });
  if (action !== "cancel") {
    clearOutputs();
    watchJob(jobId);
  }
}

function closeEditor() {
  state.editorJob = null;
  const root = document.getElementById("scriptEditor");
  root.hidden = true;
  root.innerHTML = "";
}

async function openEditor(jobId) {
  const { scripts, voice_speed: speed } = await api(`/api/jobs/${jobId}/scripts`);
  const entries = Object.entries(scripts);
  if (!entries.length) throw new Error("There is no script yet.");
  state.editorJob = jobId;
  const root = document.getElementById("scriptEditor");
  root.hidden = false;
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
        <label>Description <textarea rows="3" dir="auto" data-field="description">${escapeHtml(script.description)}</textarea></label>
        <label>Tags, separated by commas <input type="text" dir="auto" data-field="tags" value="${escapeHtml(script.tags.join(", "))}" /></label>
      </article>`;
  }).join("") + `<label class="speed">Voice speed <output>${speedText(speed)}</output><input type="range" data-field="speed" min="0.75" max="1.5" step="0.05" value="${speed}" /></label><div class="job-actions"><button type="button" class="ghost" data-editor="save">Save script</button><button type="button" data-editor="render">Save and render</button><button type="button" class="ghost" data-editor="close">Close</button></div>`;
  bindSpeed(root.querySelector('[data-field="speed"]'), root.querySelector(".speed output"));
  root.querySelectorAll(".hook-option").forEach((button) => {
    button.addEventListener("click", () => {
      const box = button.closest("article").querySelector('textarea[data-role="hook"]');
      if (box) box.value = button.textContent;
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
  root.querySelector('[data-editor="close"]').addEventListener("click", closeEditor);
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
        voice_speed: Number(document.querySelector('#scriptEditor [data-field="speed"]').value),
        lines: [...article.querySelectorAll("textarea[data-role]")].map((box) => box.value),
      },
    });
  }
}

const TIMING_LABELS = {
  analysis: "Analyze", vision: "Vision", script: "Script", voice: "Voice", master: "Master", align: "Caption timing",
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
  return stage;
}

function formatElapsed(seconds) {
  const total = Math.max(0, Math.floor(seconds || 0));
  const mins = Math.floor(total / 60);
  const secs = String(total % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

function paintJob(job) {
  const pct = Math.round((job.progress || 0) * 100);
  document.getElementById("meterFill").style.width = `${pct}%`;
  document.getElementById("progressPct").textContent = `${pct}%`;
  document.getElementById("stageLabel").textContent = `${job.status} · ${job.stage}`;
  document.getElementById("jobMessage").textContent = job.message || "";
  renderActions(job);
  renderNotes(job);
  const engineHit = [...(job.logs || [])].reverse().find((line) => /engine=/.test(line));
  document.getElementById("engineBadge").textContent = engineHit
    ? engineHit.split("engine=")[1].split(" ")[0]
    : job.status === "completed"
      ? "Export ready"
      : "Engine pending";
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
  const order = ["analysis", "commentary", "voice", "render"];
  const current = order.indexOf(stageGroup(job.stage));
  document.querySelectorAll("#stageList li").forEach((li) => {
    const idx = order.indexOf(li.dataset.stage);
    const done = job.status === "completed" || (current > idx && idx >= 0);
    li.classList.toggle("active", li.dataset.stage === stageGroup(job.stage) && job.status !== "completed");
    li.classList.toggle("done", done);
    li.querySelector("span").textContent = done ? "✓" : String(idx + 1);
  });
}

function exportFolder(item) {
  const file = item.long || item.shorts || item.metadata || "";
  return file.replace(/[/\\][^/\\]+$/, "") || file;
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
    const thumbs = (item.thumbnails || []).map((_, index) =>
      `<a href="/media/${job.id}/${lang}/thumbnail_${index + 1}.jpg" download><img src="/media/${job.id}/${lang}/thumbnail_${index + 1}.jpg?v=${Math.round(job.updated_at)}" alt="Thumbnail concept ${index + 1}" /></a>`).join("");
    const tags = escapeHtml((item.tags || []).join(", "));
    return `
      <article class="export-card">
        <h3>${lang.toUpperCase()} · ${escapeHtml(item.title || "Untitled")}</h3>
        ${long}${shorts}
        ${thumbs ? `<div class="thumbs">${thumbs}</div>` : ""}
        <p class="meta">${escapeHtml(item.description || "")}</p>
        <p class="meta">Tags: ${tags}</p>
        <p class="path">${escapeHtml(exportFolder(item))}</p>
      </article>
    `;
  }).join("");
  root.insertAdjacentHTML("beforeend", html);
}

boot();
