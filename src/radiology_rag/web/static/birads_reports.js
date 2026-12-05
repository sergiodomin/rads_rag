const form = document.querySelector("#report-form");
const input = document.querySelector("#report-text");
const fileInput = document.querySelector("#report-file");
const exampleSelect = document.querySelector("#report-example");
const modelSelect = document.querySelector("#report-model");
const runButton = document.querySelector("#report-run");
const statusMessage = document.querySelector("#message");
const resultPanel = document.querySelector("#report-result");
const emptyResult = document.querySelector("#report-empty");
const evidencePanel = document.querySelector("#report-evidence");
const examples = new Map();
let limits = {max_chars: 4500, max_pdf_bytes: 6 * 1024 * 1024};
let busy = false;

async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "La petición no se pudo completar.");
  return data;
}

function refresh() {
  const chars = Array.from(input.value).length;
  document.querySelector("#report-count").textContent =
    `${chars.toLocaleString("es")} / ${limits.max_chars.toLocaleString("es")} caracteres`;
  input.readOnly = busy;
  fileInput.disabled = busy;
  modelSelect.disabled = busy;
  exampleSelect.disabled = busy || !examples.size;
  runButton.disabled = busy || !input.value.trim() || chars > limits.max_chars;
}

function clearResult() {
  resultPanel.hidden = true;
  emptyResult.hidden = false;
  statusMessage.textContent = "";
}

function showResult(result) {
  document.querySelector("#report-category").textContent =
    result.category === null ? "Sin categoría estimable" : `BI-RADS ${result.category}`;
  document.querySelector("#report-runtime").textContent =
    `${result.model} · ${result.seconds.toLocaleString("es", {maximumFractionDigits: 1})} s`;
  const reference = document.querySelector("#report-reference");
  reference.hidden = result.reference_category === undefined;
  if (!reference.hidden) {
    const verdict = result.category === null ? "Sin predicción" :
      result.category === result.reference_category ? "Coincide" : "No coincide";
    reference.textContent = `Referencia del informe · BI-RADS ${result.reference_category} · ${verdict}`;
  }
  document.querySelector("#report-reason").textContent = result.reason;
  evidencePanel.replaceChildren();
  if (!result.evidence.length) {
    evidencePanel.textContent = "El modelo no citó ningún fragmento.";
  }
  for (const fragment of result.evidence) {
    const quote = document.createElement("blockquote");
    const text = document.createElement("p");
    text.textContent = fragment;
    const locate = document.createElement("button");
    locate.type = "button";
    locate.className = "secondary";
    locate.textContent = "Localizar en el informe";
    locate.addEventListener("click", () => {
      const start = input.value.indexOf(fragment);
      if (start < 0) return;
      input.focus();
      input.setSelectionRange(start, start + fragment.length);
    });
    quote.append(text, locate);
    evidencePanel.append(quote);
  }
  resultPanel.hidden = false;
  emptyResult.hidden = true;
}

input.addEventListener("input", () => {
  exampleSelect.value = "";
  fileInput.value = "";
  clearResult();
  refresh();
});

exampleSelect.addEventListener("change", () => {
  input.value = examples.get(exampleSelect.value) || "";
  fileInput.value = "";
  clearResult();
  refresh();
});

modelSelect.addEventListener("change", clearResult);

fileInput.addEventListener("change", async () => {
  const file = fileInput.files[0];
  if (!file) return;
  busy = true;
  input.value = "";
  exampleSelect.value = "";
  clearResult();
  refresh();
  try {
    if (/\.pdf$/i.test(file.name)) {
      if (file.size > limits.max_pdf_bytes) throw new Error("El PDF supera los 6 MiB.");
      const data = await request("/api/birads-reports/pdf", {
        method: "POST", headers: {"Content-Type": "application/pdf"}, body: file,
      });
      input.value = data.report;
    } else if (/\.txt$/i.test(file.name)) {
      if (file.size > 1048576) throw new Error("El TXT supera 1 MiB.");
      input.value = await file.text();
    } else {
      throw new Error("Usa un TXT o un PDF con texto.");
    }
    if (!input.value.trim()) throw new Error("El archivo está vacío.");
    if (Array.from(input.value).length > limits.max_chars) {
      statusMessage.textContent = "Selecciona y conserva la sección que quieres enviar al modelo.";
    }
  } catch (error) {
    fileInput.value = "";
    statusMessage.textContent = error.message;
  } finally {
    busy = false;
    refresh();
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (runButton.disabled) return;
  clearResult();
  busy = true;
  statusMessage.textContent = "Clasificando en Ollama local…";
  refresh();
  try {
    const result = await request("/api/birads-reports", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        report: input.value, model: modelSelect.value, example_id: exampleSelect.value,
      }),
    });
    showResult(result);
    statusMessage.textContent = "";
  } catch (error) {
    statusMessage.textContent = error.message;
  } finally {
    busy = false;
    refresh();
  }
});

request("/api/birads-reports").then((data) => {
  limits = data;
  for (const {id, findings} of data.examples) {
    examples.set(id, findings);
    exampleSelect.add(new Option(`Informe ${exampleSelect.length}`, id));
  }
  if (!examples.size) exampleSelect.options[0].text = "Sin informes de ejemplo";
  refresh();
}).catch((error) => {
  exampleSelect.options[0].text = "Ejemplos no disponibles";
  statusMessage.textContent = error.message;
});

const metricPercent = new Intl.NumberFormat("es", {
  style: "percent", maximumFractionDigits: 1,
});

async function updateMetrics() {
  try {
    const results = await request("/api/birads-reports/metrics");
    const rows = [];
    for (const result of results) {
      const label = result.model === "medgemma" ? "MedGemma 2 E4B" : "Qwen3-VL 2B";
      for (const [part, title] of [["first_paired_cases", "Primer corte"],
        ["sample", "Muestra fija"], ["all", "Corpus completo"]]) {
        const stats = result[part];
        if (!stats?.processed) continue;
        if (part === "all" && stats.total === result.sample.total) continue;
        const row = document.createElement("tr");
        const values = [label, title, `${stats.processed} / ${stats.total}`,
          ...[stats.accuracy, stats.macro_f1, stats.coverage, stats.cited_literal_fragment].map(value =>
            metricPercent.format(value))];
        for (const value of values) {
          const cell = document.createElement("td");
          cell.textContent = value;
          row.append(cell);
        }
        rows.push(row);
      }
    }
    document.querySelector("#report-metrics").replaceChildren(...rows);
    document.querySelector("#report-benchmark").hidden = !rows.length;
  } catch {
    // Keep the most recent snapshot when the local batch is updating its metrics.
  }
}

updateMetrics();
window.setInterval(updateMetrics, 15000);
refresh();
