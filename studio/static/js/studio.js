const state = {
  catalog: null,
  jobId: null,
  source: null,
  selected: { "en-US": true, "ur-PK": true },
  voices: {},
  jobStartedAt: null,
  elapsedTimer: null,
};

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
  await restoreJobs();
}

async function restoreJobs() {
  const data = await fetch("/api/jobs").then((r) => r.json());
  const jobs = data.jobs || [];
  if (!jobs.length) return;
  renderHistory(jobs);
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
  history.innerHTML = `<h3>Recent jobs</h3>` + jobs.slice(0, 8).map((job) => {
    const langs = Object.keys(job.outputs?.languages || {}).join(", ") || "—";
    return `<button type="button" class="history-item" data-job="${job.id}">${job.id} · ${job.source_name || "video"} · ${job.status} · ${langs}</button>`;
  }).join("");
  history.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", async () => {
      const job = await fetch(`/api/jobs/${button.dataset.job}`).then((r) => r.json());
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
      body: JSON.stringify({ language, voice_id: voiceId }),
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

function bindForm() {
  const video = document.getElementById("video");
  const drop = document.getElementById("dropZone");
  video.addEventListener("change", () => {
    document.getElementById("fileName").textContent = video.files[0]?.name || "MP4, MOV, MKV, WEBM";
  });
  drop.addEventListener("dragover", (e) => e.preventDefault());
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer.files[0]) {
      video.files = e.dataTransfer.files;
      document.getElementById("fileName").textContent = video.files[0].name;
    }
  });
  document.getElementById("jobForm").addEventListener("submit", onSubmit);
}

async function onSubmit(event) {
  event.preventDefault();
  const video = document.getElementById("video").files[0];
  if (!video) return;
  const languages = Object.keys(state.selected);
  if (!languages.length) {
    alert("Pick at least one language.");
    return;
  }
  const voices = {};
  languages.forEach((code) => {
    voices[code] = state.voices[code] || document.querySelector(`select[data-voice-for="${code}"]`)?.value;
  });
  const options = {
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
  };
  const body = new FormData();
  body.append("video", video);
  body.append("options_json", JSON.stringify(options));
  const music = document.getElementById("music").files[0];
  if (music) body.append("music", music);

  const btn = document.getElementById("submitBtn");
  btn.disabled = true;
  try {
    const job = await fetch("/api/jobs", { method: "POST", body }).then(async (r) => {
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "Could not start job");
      return data;
    });
    watchJob(job.id);
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
  }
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
    if (job.status === "completed" || job.status === "failed") {
      state.source.close();
      if (job.status === "completed") paintOutputs(job);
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
  const engineHit = [...(job.logs || [])].reverse().find((line) => /engine=/.test(line));
  document.getElementById("engineBadge").textContent = engineHit
    ? engineHit.split("engine=")[1].split(" ")[0]
    : job.status === "completed"
      ? "Export ready"
      : "Engine pending";
  if (!state.jobStartedAt) state.jobStartedAt = (job.created_at || Date.now() / 1000) * 1000;
  const tick = () => {
    const end = job.status === "completed" || job.status === "failed" ? (job.updated_at || Date.now() / 1000) * 1000 : Date.now();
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
  if (empty) empty.remove();
  const langs = job.outputs?.languages || {};
  const html = Object.entries(langs).map(([lang, item]) => {
    const long = item.long ? `<video controls src="/media/${job.id}/${lang}/long_16x9.mp4"></video><a class="download" href="/media/${job.id}/${lang}/long_16x9.mp4" download>Download 16:9</a>` : "";
    const shorts = item.shorts ? `<video controls src="/media/${job.id}/${lang}/short_9x16.mp4"></video><a class="download" href="/media/${job.id}/${lang}/short_9x16.mp4" download>Download 9:16</a>` : "";
    const tags = (item.tags || []).join(", ");
    return `
      <article class="export-card">
        <h3>${lang.toUpperCase()} · ${item.title || "Untitled"}</h3>
        ${long}${shorts}
        <p class="meta">${item.description || ""}</p>
        <p class="meta">Tags: ${tags}</p>
        <p class="path">${exportFolder(item)}</p>
      </article>
    `;
  }).join("");
  root.insertAdjacentHTML("beforeend", html);
}

boot();
