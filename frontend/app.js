// DocQA frontend. Plain JavaScript, no build step.
// All user-visible text from the server is HTML-escaped before it is inserted.

// Where the API lives. Empty = same server as this page (local use).
// For Netlify, set this in config.js to your backend URL.
const API_BASE = (window.DOCQA_API_BASE || "").replace(/\/$/, "");

const ALLOWED_EXTENSIONS = [".pdf", ".docx", ".txt", ".md"];
const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const SUGGESTIONS = [
  "Summarize the main points",
  "What limitations or open problems are discussed?",
  "What methods or data are used?",
  "What conclusions do the documents reach?",
];

const state = {
  docs: [],
  selected: new Set(),
  messages: [], // {role, content, citations?, mode?, provider?, notice?, unverified?}
  busy: false,
};

const $ = (id) => document.getElementById(id);

function esc(value) {
  return String(value).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

async function api(path, options = {}) {
  const response = await fetch(API_BASE + path, options);
  let body = null;
  try { body = await response.json(); } catch { /* non-JSON response */ }
  if (!response.ok) {
    const detail = body && body.detail;
    const message = Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : detail;
    throw new Error(message || `Request failed (HTTP ${response.status})`);
  }
  return body;
}

let toastTimer = null;
function toast(message, kind = "info") {
  const el = $("toast");
  el.textContent = message;
  el.className = `toast ${kind === "error" ? "error" : ""}`;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4500);
}

// ---------------------------------------------------------------- documents

async function loadDocuments() {
  const docs = await api("/api/documents");
  const previousIds = new Set(state.docs.map((d) => d.id));
  state.docs = docs;
  for (const doc of docs) {
    if (!previousIds.has(doc.id)) state.selected.add(doc.id); // new documents are selected by default
  }
  const currentIds = new Set(docs.map((d) => d.id));
  for (const id of [...state.selected]) {
    if (!currentIds.has(id)) state.selected.delete(id);
  }
  renderDocuments();
}

function renderDocuments() {
  const list = $("docList");
  list.innerHTML = "";
  $("docEmpty").hidden = state.docs.length > 0;

  for (const doc of state.docs) {
    const pages = doc.page_count ? `${doc.page_count} pages · ` : "";
    const li = document.createElement("li");
    li.className = "doc";
    li.innerHTML = `
      <label class="doc-main">
        <input type="checkbox" data-id="${esc(doc.id)}" ${state.selected.has(doc.id) ? "checked" : ""} />
        <span class="doc-text">
          <span class="doc-title" title="${esc(doc.title)}">${esc(doc.title)}</span>
          <span class="doc-meta" title="${esc(doc.filename)}">${esc(doc.filename)} · ${pages}${doc.chunk_count} passages</span>
        </span>
      </label>
      <div class="doc-actions">
        <a href="${API_BASE}/api/documents/${esc(doc.id)}/file" target="_blank" rel="noopener" title="Open original file">↗</a>
        <button class="icon" type="button" data-delete="${esc(doc.id)}" title="Delete document" aria-label="Delete document">🗑</button>
      </div>`;
    list.appendChild(li);
  }
  updateScope();
}

function updateScope() {
  const total = state.docs.length;
  const selected = state.docs.filter((d) => state.selected.has(d.id)).length;
  $("scopeText").textContent = total
    ? `Searching ${selected} of ${total} document${total === 1 ? "" : "s"}`
    : "Upload documents to start asking questions";
}

async function deleteDocument(id) {
  const doc = state.docs.find((d) => d.id === id);
  if (!doc || !confirm(`Delete "${doc.title}"? This cannot be undone.`)) return;
  try {
    await api(`/api/documents/${id}`, { method: "DELETE" });
    toast("Document deleted.");
    await loadDocuments();
  } catch (err) {
    toast(err.message, "error");
  }
}

$("docList").addEventListener("change", (event) => {
  const box = event.target.closest("input[type=checkbox]");
  if (!box) return;
  if (box.checked) state.selected.add(box.dataset.id);
  else state.selected.delete(box.dataset.id);
  updateScope();
});

$("docList").addEventListener("click", (event) => {
  const btn = event.target.closest("[data-delete]");
  if (btn) deleteDocument(btn.dataset.delete);
});

$("selectAll").addEventListener("click", () => {
  state.docs.forEach((d) => state.selected.add(d.id));
  renderDocuments();
});

$("selectNone").addEventListener("click", () => {
  state.selected.clear();
  renderDocuments();
});

// ---------------------------------------------------------------- upload

function setUploadStatus(text) {
  const el = $("uploadStatus");
  el.textContent = text || "";
  el.hidden = !text;
}

async function uploadFiles(fileList) {
  const accepted = [];
  for (const file of fileList) {
    const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      toast(`Skipped "${file.name}": only PDF, DOCX, TXT and MD files are supported.`, "error");
    } else if (file.size > MAX_UPLOAD_BYTES) {
      toast(`Skipped "${file.name}": larger than 25 MB.`, "error");
    } else if (file.size === 0) {
      toast(`Skipped "${file.name}": the file is empty.`, "error");
    } else {
      accepted.push(file);
    }
  }
  if (!accepted.length) return;

  const form = new FormData();
  accepted.forEach((file) => form.append("files", file));
  setUploadStatus(`Processing ${accepted.length} file${accepted.length === 1 ? "" : "s"}... this can take a moment for long PDFs.`);

  try {
    const { results } = await api("/api/documents", { method: "POST", body: form });
    const completed = results.filter((r) => r.status === "completed").length;
    const duplicates = results.filter((r) => r.status === "duplicate").length;
    const failed = results.filter((r) => r.status === "failed");

    const parts = [];
    if (completed) parts.push(`${completed} added`);
    if (duplicates) parts.push(`${duplicates} already in library`);
    if (failed.length) parts.push(`${failed.length} failed`);
    setUploadStatus(parts.join(" · "));
    setTimeout(() => setUploadStatus(""), 6000);

    for (const r of failed) toast(`"${r.filename}": ${r.error}`, "error");
    await loadDocuments();
  } catch (err) {
    setUploadStatus("");
    toast(err.message, "error");
  }
}

const dropzone = $("dropzone");
const fileInput = $("fileInput");

fileInput.addEventListener("change", () => {
  uploadFiles(fileInput.files);
  fileInput.value = "";
});

["dragenter", "dragover"].forEach((type) =>
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.add("over");
  })
);
["dragleave", "drop"].forEach((type) =>
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.remove("over");
  })
);
dropzone.addEventListener("drop", (event) => uploadFiles(event.dataTransfer.files));
dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});

// Stop the browser from opening a file if it is dropped outside the dropzone.
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => event.preventDefault());

// ---------------------------------------------------------------- answer rendering

function inlineFormat(text, msgIndex) {
  return text
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[S(\d+)\]/g, (_, n) =>
      `<button class="cite" type="button" data-msg="${msgIndex}" data-cite="${n}" title="Show source ${n}">${n}</button>`);
}

// Very small markdown subset: paragraphs, bullet lists, bold, and citation buttons.
function formatAnswer(text, msgIndex) {
  let html = "";
  let inList = false;
  for (const raw of esc(text).split("\n")) {
    const line = raw.trim();
    const bullet = /^[-*•]\s+(.*)$/.exec(line);
    if (bullet) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${inlineFormat(bullet[1], msgIndex)}</li>`;
      continue;
    }
    if (inList) { html += "</ul>"; inList = false; }
    if (line) html += `<p>${inlineFormat(line, msgIndex)}</p>`;
  }
  if (inList) html += "</ul>";
  return html;
}

function modeLabel(message) {
  switch (message.mode) {
    case "ai": return `Answered by ${message.provider === "openai" ? "OpenAI" : "Claude"} using only your documents`;
    case "extractive": return "Verbatim passages from your documents (no AI model configured)";
    case "no_evidence": return "No matching content found";
    case "no_documents": return "No documents searched";
    default: return "";
  }
}

function renderEvidence(citation, msgIndex) {
  const linkable = citation.page && citation.doc_id && citation.filename.toLowerCase().endsWith(".pdf");
  const pageLink = linkable
    ? `<a href="${API_BASE}/api/documents/${esc(citation.doc_id)}/file#page=${citation.page}" target="_blank" rel="noopener">Open PDF at page ${citation.page}</a>`
    : "";
  const location = [
    citation.page ? `Page ${citation.page}` : "Page not applicable",
    citation.section ? `Section: ${esc(citation.section)}` : null,
  ].filter(Boolean).join(" · ");
  return `
    <div class="evidence" id="ev-${msgIndex}-${citation.n}" hidden>
      <div class="ev-head">
        <strong>[S${citation.n}] ${esc(citation.title)}</strong>
        <span>${esc(citation.filename)}</span>
        <span>· ${location}</span>
        ${pageLink}
      </div>
      <blockquote>${esc(citation.text)}</blockquote>
    </div>`;
}

function renderAssistant(message, msgIndex) {
  const citations = message.citations || [];
  const notice = message.notice ? `<div class="notice">${esc(message.notice)}</div>` : "";
  const unverified = (message.unverified || []).length
    ? `<div class="warn">${message.unverified.length} quoted passage(s) could not be matched word for word to the sources. Check them before relying on them.</div>`
    : "";
  const chips = citations.map((c) =>
    `<button class="chip" type="button" data-msg="${msgIndex}" data-cite="${c.n}" title="${esc(c.title)}">[S${c.n}] ${esc(c.filename)}${c.page ? ` · p.${c.page}` : ""}</button>`
  ).join("");
  const evidence = citations.map((c) => renderEvidence(c, msgIndex)).join("");

  return `
    <div class="msg assistant">
      <div class="avatar">AI</div>
      <div class="content">
        <div class="answer">${formatAnswer(message.content, msgIndex)}</div>
        ${notice}${unverified}
        ${citations.length ? `<div class="sources-label">Sources</div><div class="chips">${chips}</div>${evidence}` : ""}
        <div class="mode-tag">${esc(modeLabel(message))}</div>
      </div>
    </div>`;
}

function renderChat() {
  const chat = $("chat");
  if (!state.messages.length && !state.busy) {
    chat.innerHTML = `
      <div class="empty">
        <h2>What would you like to know?</h2>
        <p>Answers are drawn only from the documents you have selected. Each answer shows the exact passages it came from.</p>
        <div class="suggestions">
          ${SUGGESTIONS.map((s) => `<button class="suggestion" type="button" data-suggest="${esc(s)}">${esc(s)}</button>`).join("")}
        </div>
      </div>`;
    return;
  }

  chat.innerHTML = state.messages.map((m, i) => (
    m.role === "user"
      ? `<div class="msg user"><div class="bubble">${esc(m.content)}</div></div>`
      : renderAssistant(m, i)
  )).join("") + (state.busy ? `
    <div class="msg assistant">
      <div class="avatar">AI</div>
      <div class="content"><div class="answer"><span class="typing"><span></span><span></span><span></span></span></div></div>
    </div>` : "");
  chat.scrollTop = chat.scrollHeight;
}

// Clicking a citation number or chip opens or closes its evidence card.
$("chat").addEventListener("click", (event) => {
  const suggestion = event.target.closest("[data-suggest]");
  if (suggestion) {
    ask(suggestion.dataset.suggest);
    return;
  }
  const btn = event.target.closest("[data-cite]");
  if (!btn) return;
  const card = document.getElementById(`ev-${btn.dataset.msg}-${btn.dataset.cite}`);
  if (!card) return;
  card.hidden = !card.hidden;
  if (!card.hidden) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
});

// ---------------------------------------------------------------- asking

async function ask(question) {
  question = question.trim();
  if (!question || state.busy) return;
  if (!state.docs.length) {
    toast("Upload a document first.", "error");
    return;
  }
  if (!state.selected.size) {
    toast("Select at least one document in the sidebar.", "error");
    return;
  }

  const history = state.messages.slice(-12).map(({ role, content }) => ({ role, content }));
  state.messages.push({ role: "user", content: question });
  state.busy = true;
  $("sendBtn").disabled = true;
  renderChat();

  try {
    const res = await api("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        document_ids: [...state.selected],
        history,
      }),
    });
    state.messages.push({
      role: "assistant",
      content: res.answer,
      mode: res.mode,
      provider: res.provider,
      notice: res.notice,
      citations: res.citations,
      unverified: res.unverified_quotes,
    });
  } catch (err) {
    state.messages.push({
      role: "assistant",
      content: `Something went wrong: ${err.message}`,
      mode: "error",
      citations: [],
    });
  } finally {
    state.busy = false;
    $("sendBtn").disabled = false;
    renderChat();
    $("questionInput").focus();
  }
}

const input = $("questionInput");

function autosize() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 180)}px`;
}

$("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value;
  input.value = "";
  autosize();
  ask(question);
});

input.addEventListener("input", autosize);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});

$("clearChat").addEventListener("click", () => {
  if (state.busy) return;
  state.messages = [];
  renderChat();
});

// ---------------------------------------------------------------- startup

async function loadHealth() {
  try {
    const health = await api("/api/health");
    const badge = $("modeBadge");
    if (health.mode === "ai") {
      badge.textContent = `AI answers enabled (${health.ai_provider === "openai" ? "OpenAI" : "Claude"})`;
      badge.classList.add("ai");
    } else {
      badge.textContent = "Verbatim mode: set ANTHROPIC_API_KEY or OPENAI_API_KEY for AI-written answers";
    }
  } catch {
    $("modeBadge").textContent = "Server unreachable";
  }
}

loadHealth();
loadDocuments().catch((err) => toast(err.message, "error"));
renderChat();
