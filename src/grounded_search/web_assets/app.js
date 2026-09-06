"use strict";

const elements = {
  status: document.querySelector("#index-status"),
  documentsPath: document.querySelector("#documents-path"),
  sourceCount: document.querySelector("#source-count"),
  chunkCount: document.querySelector("#chunk-count"),
  termCount: document.querySelector("#term-count"),
  sourceList: document.querySelector("#source-list"),
  fileUpload: document.querySelector("#file-upload"),
  fileSelection: document.querySelector("#file-selection"),
  overwriteExisting: document.querySelector("#overwrite-existing"),
  uploadButton: document.querySelector("#upload-button"),
  rebuildButton: document.querySelector("#rebuild-button"),
  searchForm: document.querySelector("#search-form"),
  query: document.querySelector("#query"),
  resultLimit: document.querySelector("#result-limit"),
  minimumScore: document.querySelector("#minimum-score"),
  searchButton: document.querySelector("#search-button"),
  message: document.querySelector("#message"),
  resultCount: document.querySelector("#result-count"),
  results: document.querySelector("#results"),
};

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
let indexReady = false;
let corpusBusy = false;

async function request(path, options = {}) {
  const requestOptions = { ...options };
  if (requestOptions.method === "POST") {
    requestOptions.headers = {
      "Content-Type": "application/json",
      "X-Grounded-Search": "1",
      ...requestOptions.headers,
    };
  }

  const response = await fetch(path, requestOptions);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || `Request failed with status ${response.status}`);
  }
  return payload;
}

function setMessage(text = "", kind = "info") {
  elements.message.textContent = text;
  elements.message.classList.toggle("is-visible", Boolean(text));
  elements.message.classList.toggle("is-error", kind === "error");
}

function setSearchAvailability(ready) {
  indexReady = ready;
  elements.searchButton.disabled = !ready;
  elements.query.disabled = !ready;
  elements.resultLimit.disabled = !ready;
  elements.minimumScore.disabled = !ready;
}

function selectedFiles() {
  return Array.from(elements.fileUpload.files || []);
}

function updateFileSelection() {
  const files = selectedFiles();
  elements.uploadButton.disabled = corpusBusy || files.length === 0;

  if (!files.length) {
    elements.fileSelection.textContent = "TXT, MD, PDF, or DOCX";
    return;
  }

  const oversized = files.find((file) => file.size > MAX_UPLOAD_BYTES);
  if (oversized) {
    elements.fileSelection.textContent = `${oversized.name} exceeds the 10 MB limit.`;
    return;
  }

  const totalBytes = files.reduce((total, file) => total + file.size, 0);
  const label = files.length === 1 ? files[0].name : `${files.length} files selected`;
  elements.fileSelection.textContent = `${label} · ${formatBytes(totalBytes)}`;
}

function setCorpusBusy(busy) {
  corpusBusy = busy;
  elements.fileUpload.disabled = busy;
  elements.overwriteExisting.disabled = busy;
  elements.rebuildButton.disabled = busy;
  updateFileSelection();
}

function setStatusAppearance(label, kind) {
  elements.status.textContent = label;
  elements.status.className = `status-badge is-${kind}`;
}

function replaceSourceList(sources) {
  elements.sourceList.replaceChildren();
  if (!sources.length) {
    const emptyItem = document.createElement("li");
    emptyItem.className = "muted";
    emptyItem.textContent = "No indexed files.";
    elements.sourceList.append(emptyItem);
    return;
  }

  for (const source of sources) {
    const item = document.createElement("li");
    item.textContent = source;
    elements.sourceList.append(item);
  }
}

function applyStatus(payload) {
  elements.documentsPath.textContent = payload.documents_directory;
  elements.documentsPath.title = payload.documents_directory;

  if (!payload.ready) {
    setStatusAppearance("Not built", "error");
    elements.sourceCount.textContent = "—";
    elements.chunkCount.textContent = "—";
    elements.termCount.textContent = "—";
    replaceSourceList([]);
    setSearchAvailability(false);
    setMessage(payload.message, "error");
    return;
  }

  const summary = payload.summary;
  setStatusAppearance("Ready", "ready");
  elements.sourceCount.textContent = formatInteger(summary.source_count);
  elements.chunkCount.textContent = formatInteger(summary.chunk_count);
  elements.termCount.textContent = formatInteger(summary.vocabulary_size);
  replaceSourceList(summary.sources);
  setSearchAvailability(true);
}

async function refreshStatus() {
  setStatusAppearance("Checking", "loading");
  setSearchAvailability(false);
  try {
    const payload = await request("/api/status");
    applyStatus(payload);
  } catch (error) {
    setStatusAppearance("Unavailable", "error");
    setSearchAvailability(false);
    setMessage(error.message, "error");
  }
}

function makeEmptyState(title, description) {
  const container = document.createElement("div");
  container.className = "empty-state";

  const index = document.createElement("span");
  index.className = "empty-index";
  index.setAttribute("aria-hidden", "true");
  index.textContent = "00";

  const heading = document.createElement("h3");
  heading.textContent = title;

  const paragraph = document.createElement("p");
  paragraph.textContent = description;

  container.append(index, heading, paragraph);
  return container;
}

function makeResultCard(result) {
  const card = document.createElement("article");
  card.className = "result-card";
  card.setAttribute("aria-label", `Result ${result.rank}: ${result.citation}`);

  const rank = document.createElement("div");
  rank.className = "result-rank";
  const rankLabel = document.createElement("span");
  rankLabel.textContent = "Rank";
  const rankValue = document.createElement("strong");
  rankValue.textContent = String(result.rank).padStart(2, "0");
  rank.append(rankLabel, rankValue);

  const body = document.createElement("div");
  body.className = "result-body";

  const topLine = document.createElement("div");
  topLine.className = "result-topline";
  const citation = document.createElement("h3");
  citation.className = "citation";
  citation.textContent = result.citation;
  const combinedScore = document.createElement("span");
  combinedScore.className = "combined-score";
  combinedScore.textContent = `${(result.score * 100).toFixed(1)}% match`;
  topLine.append(citation, combinedScore);

  const scoreTrack = document.createElement("div");
  scoreTrack.className = "score-track";
  scoreTrack.setAttribute("aria-hidden", "true");
  const scoreFill = document.createElement("div");
  scoreFill.className = "score-fill";
  scoreFill.style.width = `${Math.max(0, Math.min(100, result.score * 100))}%`;
  scoreTrack.append(scoreFill);

  const scoreDetails = document.createElement("p");
  scoreDetails.className = "score-details";
  const tfidf = document.createElement("span");
  tfidf.textContent = `TF-IDF ${result.tfidf_score.toFixed(4)}`;
  const bm25 = document.createElement("span");
  bm25.textContent = `BM25 ${result.bm25_score.toFixed(4)}`;
  const chunkId = document.createElement("span");
  chunkId.textContent = result.chunk.chunk_id;
  scoreDetails.append(tfidf, bm25, chunkId);

  const matchedTerms = document.createElement("p");
  matchedTerms.className = "matched-terms";
  matchedTerms.setAttribute("aria-label", "Matched query terms");
  for (const term of result.matched_terms) {
    const termLabel = document.createElement("span");
    termLabel.textContent = term;
    matchedTerms.append(termLabel);
  }

  const evidence = document.createElement("p");
  evidence.className = "evidence";
  evidence.textContent = result.chunk.text;

  body.append(topLine, scoreTrack, scoreDetails, matchedTerms, evidence);
  card.append(rank, body);
  return card;
}

function renderResults(payload) {
  elements.results.replaceChildren();
  elements.resultCount.textContent = `${payload.result_count} ${
    payload.result_count === 1 ? "result" : "results"
  }`;

  if (!payload.results.length) {
    elements.results.append(
      makeEmptyState(
        "No matching evidence",
        "Try terms that appear in your documents, broaden the query, or lower the minimum score.",
      ),
    );
    return;
  }

  const fragment = document.createDocumentFragment();
  for (const result of payload.results) {
    fragment.append(makeResultCard(result));
  }
  elements.results.append(fragment);
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.addEventListener("load", () => {
      const result = String(reader.result || "");
      const separator = result.indexOf(",");
      if (separator === -1) {
        reject(new Error(`Could not read ${file.name}.`));
        return;
      }
      resolve(result.slice(separator + 1));
    });
    reader.addEventListener("error", () => {
      reject(new Error(`Could not read ${file.name}.`));
    });
    reader.readAsDataURL(file);
  });
}

elements.fileUpload.addEventListener("change", updateFileSelection);

elements.uploadButton.addEventListener("click", async () => {
  const files = selectedFiles();
  if (!files.length) {
    setMessage("Choose at least one document to upload.", "error");
    return;
  }

  const oversized = files.filter((file) => file.size > MAX_UPLOAD_BYTES);
  if (oversized.length) {
    setMessage(
      `These files exceed the 10 MB limit: ${oversized.map((file) => file.name).join(", ")}.`,
      "error",
    );
    return;
  }

  setCorpusBusy(true);
  setSearchAvailability(false);
  setStatusAppearance("Uploading", "loading");
  setMessage(`Uploading ${files.length} ${files.length === 1 ? "document" : "documents"}…`);

  const uploaded = [];
  const failures = [];
  try {
    for (const [index, file] of files.entries()) {
      elements.uploadButton.textContent = `Uploading ${index + 1} of ${files.length}…`;
      try {
        const contentBase64 = await fileToBase64(file);
        const payload = await request("/api/upload", {
          method: "POST",
          body: JSON.stringify({
            filename: file.name,
            content_base64: contentBase64,
            overwrite: elements.overwriteExisting.checked,
          }),
        });
        uploaded.push(payload.file);
      } catch (error) {
        failures.push(`${file.name}: ${error.message}`);
      }
    }

    if (uploaded.length) {
      elements.uploadButton.textContent = "Rebuilding index…";
      setStatusAppearance("Building", "loading");
      const buildPayload = await request("/api/build", {
        method: "POST",
        body: "{}",
      });
      await refreshStatus();
      elements.fileUpload.value = "";
      updateFileSelection();

      const report = buildPayload.report;
      const successMessage = `Uploaded ${uploaded.length} and indexed ${report.document_count} documents into ${report.chunk_count} chunks.`;
      setMessage(
        failures.length ? `${successMessage} Could not upload ${failures.join("; ")}` : successMessage,
        failures.length ? "error" : "info",
      );
      if (!failures.length) {
        elements.query.focus();
      }
    } else {
      await refreshStatus();
      setMessage(`No files were uploaded. ${failures.join("; ")}`, "error");
    }
  } catch (error) {
    await refreshStatus();
    setMessage(`Files were uploaded, but the index rebuild failed: ${error.message}`, "error");
  } finally {
    elements.uploadButton.textContent = "Upload and rebuild";
    setCorpusBusy(false);
  }
});

elements.rebuildButton.addEventListener("click", async () => {
  setCorpusBusy(true);
  setSearchAvailability(false);
  setStatusAppearance("Building", "loading");
  setMessage("Reading documents and rebuilding the local index…");
  try {
    const payload = await request("/api/build", {
      method: "POST",
      body: "{}",
    });
    await refreshStatus();
    const report = payload.report;
    setMessage(
      `Indexed ${report.document_count} documents into ${report.chunk_count} searchable chunks.`,
    );
    elements.query.focus();
  } catch (error) {
    await refreshStatus();
    setMessage(`Rebuild failed: ${error.message}`, "error");
  } finally {
    setCorpusBusy(false);
  }
});

elements.searchForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!indexReady) {
    setMessage("Build the index before searching.", "error");
    return;
  }

  const query = elements.query.value.trim();
  if (!query) {
    setMessage("Enter at least one searchable term.", "error");
    elements.query.focus();
    return;
  }

  elements.searchButton.disabled = true;
  elements.searchButton.textContent = "Searching…";
  setMessage("");
  try {
    const payload = await request("/api/search", {
      method: "POST",
      body: JSON.stringify({
        query,
        limit: Number(elements.resultLimit.value),
        min_score: Number(elements.minimumScore.value),
      }),
    });
    renderResults(payload);
    setMessage(
      payload.result_count
        ? `Showing evidence for “${payload.query}”.`
        : `No indexed passage matched “${payload.query}”.`,
      payload.result_count ? "info" : "error",
    );
  } catch (error) {
    setMessage(error.message, "error");
  } finally {
    elements.searchButton.disabled = false;
    elements.searchButton.textContent = "Search evidence";
  }
});

function formatInteger(value) {
  return new Intl.NumberFormat().format(value);
}

function formatBytes(value) {
  if (value < 1024) {
    return `${value} B`;
  }
  if (value < 1024 * 1024) {
    return `${(value / 1024).toFixed(1)} KB`;
  }
  return `${(value / (1024 * 1024)).toFixed(1)} MB`;
}

refreshStatus();
