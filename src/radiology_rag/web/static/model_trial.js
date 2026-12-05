"use strict";
const $ = id => document.getElementById(id);
let cases = [];
let models = [];

function node(tag, value, className) {
  const element = document.createElement(tag);
  element.textContent = value;
  if (className) element.className = className;
  return element;
}

async function api(payload) {
  const response = await fetch("/api/model-trial", payload ? {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
  } : {});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

function resetQuestion() {
  const question = cases.find(entry => entry.id === $("case").value);
  $("trial-question").textContent = question.question;
  $("trial-results").replaceChildren();
  $("trial-evidence").hidden = true;
  $("trial-evidence").open = false;
  $("message").textContent = "";
}

function showSources(sources) {
  $("trial-sources").replaceChildren();
  for (const source of sources) {
    const section = node("section", "", "evidence");
    const address = source.pages.length ? "páginas " + source.pages.join(", ") :
      [source.xml_element_id, source.table_row ? "fila " + source.table_row : ""]
        .filter(Boolean).join(" · ");
    const link = node("a", "Abrir documento ↗");
    const page = source.pages.length ? "#page=" + source.pages[0] : "";
    link.href = "/documents/" + encodeURIComponent(source.document_id) + ".pdf" + page;
    link.target = "_blank";
    link.rel = "noopener";
    section.append(node("strong", [source.id, source.version, address].join(" · ")),
      node("pre", source.text), link);
    $("trial-sources").append(section);
  }
  $("trial-evidence").hidden = false;
}

function showResult(result) {
  const card = node("article", "", "card");
  card.append(node("h2", result.model),
    node("p", result.seconds.toFixed(2) + " s · carga en frío", "muted"));
  if (!result.valid || result.done_reason !== "stop") {
    card.append(node("p", "Respuesta incompleta o con formato inválido.", "notice"));
  } else if (result.abstained) {
    card.append(node("p", "El modelo se abstuvo."));
  }
  if (result.answer) card.append(node("blockquote", result.answer));
  if (result.expected) {
    const verdict = result.correct ? "Acierto" : "Fallo";
    card.append(node("p", verdict + " · clave " + result.expected, "summary"));
  } else if (result.absence) {
    const verdict = result.strict_abstention ? "Abstención correcta" :
      result.abstained ? "Detectó la ausencia, con formato incorrecto" : "Faltó abstenerse";
    card.append(node("p", verdict + " · la edición solicitada no está disponible", "summary"));
  } else {
    card.append(node("p", "Pregunta abierta · revisión documental manual", "muted"));
  }
  if (result.cited.length) card.append(node("p", "Citas indicadas: " + result.cited.join(", ")));
  $("trial-results").append(card);
  showSources(result.sources);
}

$("case").addEventListener("change", resetQuestion);
$("trial").addEventListener("submit", async event => {
  event.preventDefault();
  const controls = [$("case"), $("trial-model"), $("trial-run")];
  if (controls[2].disabled) return;
  const selected = $("trial-model").value;
  const queue = selected === "both" ? models : models.filter(model => model.id === selected);
  controls.forEach(control => { control.disabled = true; });
  resetQuestion();
  try {
    for (const model of queue) {
      $("message").textContent = "Ejecutando " + model.label + "…";
      try {
        showResult(await api({case: $("case").value, model: model.id}));
      } catch (error) {
        $("trial-results").append(node("p", model.label + " · " + error.message, "notice"));
      }
    }
  } finally {
    $("message").textContent = "";
    controls.forEach(control => { control.disabled = false; });
  }
});

(async () => {
  try {
    const data = await api();
    cases = data.cases;
    models = data.models;
    $("test-settings").textContent = data.context_tokens.toLocaleString("es-ES") + " tokens · texto";
    for (const [label, batch] of [["Cuestionario PI-RADS", "quiz"], ["Batería mixta", "mixed"]]) {
      const group = document.createElement("optgroup");
      group.label = label;
      for (const item of cases.filter(entry => entry.batch === batch)) {
        group.append(new Option(item.id + " · " + item.question.split("\n")[0], item.id));
      }
      $("case").append(group);
    }
    $("trial-model").append(new Option("Ambos, uno después del otro", "both"),
      ...models.map(model => new Option(model.label, model.id)));
    resetQuestion();
    for (const id of ["case", "trial-model", "trial-run"]) $(id).disabled = false;
  } catch (error) {
    $("message").textContent = error.message;
  }
})();
