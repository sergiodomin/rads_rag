const form = document.querySelector("#image-form");
const caseSelect = document.querySelector("#image-case");
const fileInput = document.querySelector("#image-files");
const referenceInput = document.querySelector("#image-reference");
const grid = document.querySelector("#volume-grid");
const toolbar = document.querySelector("#volume-toolbar");
const slider = document.querySelector("#slice-slider");
const previous = document.querySelector("#slice-previous");
const next = document.querySelector("#slice-next");
const position = document.querySelector("#slice-position");
const caption = document.querySelector("#image-caption");
const runButton = document.querySelector("#image-run");
const statusMessage = document.querySelector("#message");
const resultPanel = document.querySelector("#image-result");
const cases = new Map();
const blocks = new Map();
const paneNames = ["T2 axial", "ADC", "DWI de b alto"];
const panes = Array.from(grid.querySelectorAll("figure"), element => ({
  label: element.querySelector("figcaption"),
  canvas: element.querySelector("canvas"),
  uploaded: element.querySelector("img"),
}));
let uploads = [];
let maxBytes = 4 * 1024 * 1024;
let busy = false;
let sliceIndex = 0;
let renderId = 0;
let lastWheelTime = -Infinity;

async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "La petición no se pudo completar.");
  return data;
}

function refresh() {
  caseSelect.disabled = busy;
  fileInput.disabled = busy;
  referenceInput.disabled = busy;
  runButton.disabled = busy || (!caseSelect.value && !uploads.length);
  document.querySelector("#image-upload").hidden = Boolean(caseSelect.value);
}

function loadBlock(url) {
  if (!blocks.has(url)) {
    const image = new Image();
    image.src = url;
    blocks.set(url, image.decode().then(() => image).catch(error => {
      blocks.delete(url);
      throw error;
    }));
  }
  return blocks.get(url);
}

function showUploads() {
  renderId += 1;
  toolbar.hidden = true;
  grid.removeAttribute("tabindex");
  panes.forEach((pane, index) => {
    pane.canvas.hidden = true;
    pane.label.textContent = `Imagen ${index + 1}`;
    pane.uploaded.hidden = !uploads[index];
    if (uploads[index]) {
      pane.uploaded.src = uploads[index];
      pane.uploaded.alt = `Imagen de RM cargada ${index + 1}`;
    } else {
      pane.uploaded.removeAttribute("src");
    }
  });
  caption.textContent = uploads.length ? "Cortes cargados." :
    "Selecciona un estudio o carga imágenes.";
}

async function showSlice(index) {
  const study = cases.get(caseSelect.value);
  if (!study) return;
  sliceIndex = Math.max(0, Math.min(study.slice_count - 1, index));
  const requestId = ++renderId;
  const nativeSlice = study.slice_numbers[sliceIndex];
  const {columns, tile, pixels, left, top} = study.layout;
  const block = Math.floor(sliceIndex / columns);
  const col = sliceIndex % columns;
  slider.max = study.slice_count;
  slider.value = sliceIndex + 1;
  slider.setAttribute("aria-valuetext", `Corte ${sliceIndex + 1} de ${study.slice_count}`);
  position.textContent = `${sliceIndex + 1} / ${study.slice_count} · T2 ${nativeSlice}`;
  previous.disabled = sliceIndex === 0;
  next.disabled = sliceIndex === study.slice_count - 1;
  toolbar.hidden = false;
  grid.tabIndex = 0;
  try {
    const image = await loadBlock(study.previews[block]);
    if (requestId !== renderId) return;
    panes.forEach((pane, row) => {
      pane.canvas.width = pixels;
      pane.canvas.height = pixels;
      pane.canvas.getContext("2d").drawImage(
        image, col * tile + left, row * tile + top, pixels, pixels, 0, 0, pixels, pixels,
      );
      pane.canvas.setAttribute("aria-label", `${paneNames[row]}, corte T2 ${nativeSlice}`);
      pane.canvas.hidden = false;
    });
    for (const adjacent of [block - 1, block + 1]) {
      if (study.previews[adjacent]) loadBlock(study.previews[adjacent]).catch(() => {});
    }
  } catch {
    if (requestId !== renderId) return;
    panes.forEach(pane => { pane.canvas.hidden = true; });
    caption.textContent = "No se pudo cargar ese corte.";
  }
}

function resetResult() {
  resultPanel.hidden = true;
  statusMessage.textContent = "";
}

function selectStudy() {
  resetResult();
  const selected = cases.get(caseSelect.value);
  if (selected) {
    caption.textContent = "Rueda o flechas para recorrer los tres volúmenes.";
    panes.forEach((pane, index) => {
      pane.label.textContent = paneNames[index];
      pane.canvas.hidden = true;
      pane.uploaded.hidden = true;
    });
    showSlice(Math.floor((selected.slice_count - 1) / 2));
  } else {
    showUploads();
  }
  refresh();
}

caseSelect.addEventListener("change", selectStudy);
slider.addEventListener("input", () => showSlice(Number(slider.value) - 1));
previous.addEventListener("click", () => showSlice(sliceIndex - 1));
next.addEventListener("click", () => showSlice(sliceIndex + 1));
grid.addEventListener("wheel", event => {
  if (!cases.has(caseSelect.value) || event.ctrlKey || !event.deltaY) return;
  event.preventDefault();
  if (event.timeStamp - lastWheelTime < 55) return;
  lastWheelTime = event.timeStamp;
  showSlice(sliceIndex + Math.sign(event.deltaY));
}, {passive: false});
grid.addEventListener("keydown", event => {
  const direction = {ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1}[event.key];
  if (!direction || !cases.has(caseSelect.value)) return;
  event.preventDefault();
  showSlice(sliceIndex + direction);
});

referenceInput.addEventListener("change", resetResult);

function readImage(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("No se pudo leer una imagen."));
    reader.readAsDataURL(file);
  });
}

fileInput.addEventListener("change", async () => {
  resetResult();
  uploads = [];
  showUploads();
  const files = Array.from(fileInput.files);
  busy = true;
  refresh();
  try {
    if (files.length > 3 || files.reduce((total, file) => total + file.size, 0) > maxBytes) {
      throw new Error("Selecciona hasta tres imágenes que sumen como máximo 4 MiB.");
    }
    if (files.some(file => !["image/png", "image/jpeg", "image/webp"].includes(file.type))) {
      throw new Error("Usa archivos PNG, JPEG o WebP.");
    }
    uploads = await Promise.all(files.map(readImage));
    showUploads();
  } catch (error) {
    statusMessage.textContent = error.message;
    fileInput.value = "";
  } finally {
    busy = false;
    refresh();
  }
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (runButton.disabled) return;
  resetResult();
  busy = true;
  statusMessage.textContent = "Procesando imágenes en Ollama local…";
  refresh();
  try {
    const body = caseSelect.value ? {case_id: caseSelect.value} : {
      images: uploads.map(path => path.split(",", 2)[1]),
      reference: referenceInput.value || null,
    };
    const result = await request("/api/image-trial", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
    });
    document.querySelector("#image-category").textContent =
      result.category ? `PI-RADS ${result.category}` : "Indeterminada";
    document.querySelector("#image-reference-result").textContent =
      result.reference ? `PI-RADS ${result.reference}` : "Sin etiqueta";
    let comparison = "";
    if (result.reference) {
      comparison = result.category === null ? "Sin predicción comparable" :
        result.category === result.reference ? "Coincide" : "No coincide";
    }
    const seconds = `${result.seconds.toLocaleString("es", {maximumFractionDigits: 1})} s`;
    document.querySelector("#image-match").textContent =
      [result.reference_source, comparison, seconds].filter(Boolean).join(" · ");
    document.querySelector("#image-reason").textContent = result.reason;
    resultPanel.hidden = false;
    statusMessage.textContent = "";
  } catch (error) {
    statusMessage.textContent = error.message;
  } finally {
    busy = false;
    refresh();
  }
});

request("/api/image-trial").then(data => {
  maxBytes = data.max_upload_bytes;
  data.cases.forEach((item, index) => {
    cases.set(item.id, item);
    caseSelect.add(new Option(`Caso PI-CAI ${index + 1}`, item.id));
  });
  if (data.cases.length && !busy && !fileInput.files.length) {
    caseSelect.value = data.cases[0].id;
    selectStudy();
  }
}).catch(error => {
  statusMessage.textContent = error.message;
});

refresh();
