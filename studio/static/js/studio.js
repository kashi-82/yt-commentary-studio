const state = { catalog: null, jobId: null, source: null };

async function boot() {
  const [health, catalog] = await Promise.all([
    fetch("/api/health").then((r) => r.json()),
    fetch("/api/catalog").then((r) => r.json()),
  ]);
  state.catalog = catalog;
  renderHealth(health);
  renderLanguages(catalog);
  bindForm();
  await restoreJobs();
}

async function restoreJobs() {
  const data = await fetch("/api/jobs").then((r) => r.json());
  const jobs = data.jobs || [];
  if (!jobs.length) return;
  renderHistory(jobs);
  const latest = jobs[0];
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

function renderLanguages(catalog) {
  const root = document.getElementById("langGrid");
  root.innerHTML = "";
  catalog.languages.forEach((lang) => {
    const card = document.createElement("div");
    card.className = "lang-card";
    const voices = catalog.voices[lang.code] || [];
    card.innerHTML = `
      <label class="check"><input type="checkbox" name="lang" value="${lang.code}" ${lang.code === "en" || lang.code === "ur" ? "checked" : ""}/> ${lang.label}</label>
      <select data-voice-for="${lang.code}">
        ${voices.map((v) => `<option value="${v.id}">${v.label}</option>`).join("")}
      </select>
    `;
    root.appendChild(card);
  });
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
  const languages = [...document.querySelectorAll("input[name=lang]:checked")].map((el) => el.value);
  if (!languages.length) {
    alert("Pick at least one language.");
    return;
  }
  const voices = {};
  languages.forEach((code) => {
    voices[code] = document.querySelector(`select[data-voice-for="${code}"]`).value;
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

function paintJob(job) {
  document.getElementById("meterFill").style.width = `${Math.round((job.progress || 0) * 100)}%`;
  document.getElementById("stageLabel").textContent = `${job.status} · ${job.stage}`;
  document.getElementById("jobMessage").textContent = job.message || "";
  const logBox = document.getElementById("logBox");
  logBox.textContent = (job.logs || []).join("\n");
  logBox.scrollTop = logBox.scrollHeight;
  const order = ["analysis", "commentary", "voice", "master", "render"];
  const current = order.indexOf(job.stage);
  document.querySelectorAll("#stageList li").forEach((li) => {
    const idx = order.indexOf(li.dataset.stage);
    li.classList.toggle("active", li.dataset.stage === job.stage);
    li.classList.toggle("done", job.status === "completed" || (current > idx && idx >= 0));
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
    const long = item.long ? `<video controls src="/media/${job.id}/${lang}/long_16x9.mp4"></video>` : "";
    const shorts = item.shorts ? `<video controls src="/media/${job.id}/${lang}/short_9x16.mp4"></video>` : "";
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
