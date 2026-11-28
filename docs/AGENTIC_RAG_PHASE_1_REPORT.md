# RADS-Agent · Informe Phase 1

Fecha: **2026-11-26**. Estado: implementación funcional con verificación de software
y fixtures; calidad de las decisiones del modelo nativo todavía no evaluada.

## Implementación y alcance

Se añade un agente documental acotado al repositorio existente. Un LLM selecciona
acciones JSON y el controlador valida contratos, permisos, transiciones y presupuesto.
Puede recuperar otra vez según la evidencia pendiente, acumular fuentes con identidad
estable, responder mediante el generador común o abstenerse. No se implementan las
fases 2–7, clasificación clínica ni autonomía sobre pacientes.

La implementación parte del commit `347e1b7`. Las diferencias introducidas son el
núcleo agéntico, una interfaz
de generación común reutilizable, brazos nuevos del laboratorio y notebooks 04–06.
No se cambian pesos, índices, configuraciones privadas ni condiciones históricas.

## Arquitectura y decisiones

```mermaid
flowchart LR
  Q[Pregunta] --> P[LLM · acción JSON]
  P --> V[Validación y cotas]
  V --> T[Herramientas documentales]
  T --> E[Estado y evidencias E]
  E --> P
  V --> F[Generación común con contexto final]
  F --> C[Citas S y correspondencia con E]
  V --> A[Abstención]
  C --> O[Respuesta y traza local]
  A --> O
```

- Núcleo separado de GPU, HTTP y proveedor mediante un backend sustituible. No se
  añaden dependencias. Los contratos usan dataclasses y validación JSON propia.
- Adaptador pequeño sobre `_retrieve`; no se copia BM25, dense, RRF, comparación
  ni reranking. El lock existente serializa chat, agente y laboratorio.
- `FusedRAG.generate_sources` extrae la generación existente para recibir evidencia
  acumulada; reutiliza `pack_context`, el VLM, control de citas y trazas. El baseline
  mantiene su recuperación y sus endpoints.
- Selección de herramientas mediante JSON estructurado de la aplicación, usando
  `response_format`; no se afirma tool calling nativo.
- Dos recuperaciones, cuatro herramientas, cinco llamadas máximas incluyendo la
  respuesta final. Tokenizer real para planificación, reserva conservadora para la
  respuesta final, plazo y límites configurables dentro de techos explícitos.
- IDs E estables entre iteraciones; IDs S locales al contexto final. Los requisitos
  declarados deben conservar sus evidencias citadas; si se pierden, se abstiene.
- Suficiencia, cobertura semántica y posibles contradicciones son juicios del modelo,
  etiquetados experimentales. Los controles de identidad y permisos son deterministas.

Herramientas: `search_guideline_text`, `search_visual_evidence`, `inspect_evidence`
y `list_document_versions`. Sólo consultan documentación local disponible. Buscar una
figura usa metadatos; su contenido sólo se interpreta si se envía el PNG al VLM final.
No hay herramientas de shell, rutas/URLs arbitrarias, descargas o escritura de índices.

## Archivos creados y modificados

| Área | Archivos |
|---|---|
| Núcleo nuevo | `agents/__init__.py`, `contracts.py`, `state.py`, `tools.py`, `evidence.py`, `runner.py` |
| Adaptador y fixtures | `agents/local.py`, `agents/examples.py` |
| Evaluación nueva | `evaluation/agentic.py`, `evaluation/agent_dataset.py` |
| Scripts nuevos | `scripts/run_agent.py`, `scripts/prepare_agent_development.py` |
| Plantilla nueva | `data/templates/agent_development.v1.json` |
| Integración modificada | `fusion.py`, `generation/vision.py`, `evaluation/lab.py`, `web/server.py` |
| Frontend modificado | `web/static/index.html`, `app.js`, `app.css`, `lab.html`, `lab.js` |
| Tests nuevos | `tests/test_agents.py`, `tests/test_agent_integration.py` |
| Notebooks nuevos | `04_tool_calling_and_structured_outputs`, `05_agentic_rag_from_scratch`, `06_agentic_rag_evaluation` |
| Documentación | README, roadmap, `agentic_rag.md`, `agentic_rag_evaluation.md`, validación y este informe |

Las rutas de módulos de la tabla parten de `src/radiology_rag/`. Los notebooks son
`.ipynb` fuente sin salidas.

El dataset local pasa a revisión 2 con 51 consultas: las 48 originales se conservaron
exactamente y se añadieron tres controles dev draft. El subconjunto agéntico contiene
13 consultas dev. No se cambian grupos, splits ni estado de revisión de casos existentes.
El original previo a la extensión queda respaldado localmente fuera de Git.

## Interfaces

- `AgentRunner(backend, limits=Limits(...)).run(question, system=..., version=...)`.
- `AgentService(engine).respond(payload)` para el adaptador local real.
- `POST /api/agent`, independiente de las tres rutas previas.
- Selector del chat: Agentic RAG y comparación secuencial chat/agente.
- Laboratorio: B0/B1 con generador común, B2 textual, B3 multimodal y B4 en dos
  modalidades. Condiciones históricas conservadas. Estrategias `equal_total` y
  `architecture_specific`, con máximo de 12 llamadas potenciales por lote.

El resultado contiene fuentes, suficiencia, limitaciones, requisitos pendientes,
consultas y herramientas por ronda, motivo de parada, tokens, latencias y run_id.
Las trazas completas están en `output/agent/` y `output/lab/`, excluidos de Git.

## Verificación realizada

| Comprobación | Resultado real |
|---|---|
| Suite completa | **232 passed**, sin GPU, pesos ni servicios externos; HTTP sólo loopback con fixtures |
| Ruff | Aprobado para `src`, `tests`, `scripts` |
| JavaScript | `node --check` aprobado en `app.js` y `lab.js` |
| Notebooks 04, 05 y 06 | Ejecutados desde kernels nuevos con flags reales desactivados; todas las celdas aprobadas |
| Preservación del dataset | Igualdad exacta de los 48 casos originales; sólo tres adiciones dev draft |
| Demo sintética CLI | Dos recuperaciones, dos herramientas, cuatro llamadas simuladas incluyendo respuesta final; terminación `answer` |
| Servicio real con proveedor simulado | Adaptadores locales, hashes, lock, generación común, mapa S→E y persistencia comprobados de extremo a extremo |
| HTTP del servidor recargado | Página y metadata disponibles, 51 casos, 11 condiciones y dos perfiles; `/api/agent` rechaza pregunta vacía con 400 sin inferencia |
| Inspección de UI | Selector muestra agente/comparación; `/lab` presenta los brazos y estrategias. No se ejecutó una consulta nativa desde el navegador |
| Publicación | Auditoría de archivos publicables aprobada; notebooks sin salidas y artefactos privados excluidos |

Las pruebas cubren también JSON/argumentos inválidos, herramienta desconocida,
duplicados, búsquedas repetidas, límites, timeout, cancelación, abstención, fallos de
generación/herramientas, evidencia no verificada, pérdida de contexto, filtros,
versiones no disponibles, bloqueo por contradicción declarada y aislamiento de permisos
frente a instrucciones maliciosas recuperadas. El test no demuestra inmunidad general
a prompt injection ni calidad clínica de las respuestas.

Los fallos encontrados durante el desarrollo se corrigieron antes de la suite final;
no se omiten tests de esa suite. **No ejecutados:** inferencia agéntica nativa, benchmark
pareado RADS, revisión experta, pruebas reales de tool calling nativo y medición VRAM.
No se descargaron modelos ni se usaron proveedores remotos de pago.

## Ejecución educativa

```powershell
uv run python scripts/run_agent.py
uv run python scripts/prepare_agent_development.py
uv run python scripts/execute_notebooks.py 04_tool_calling_and_structured_outputs.ipynb 05_agentic_rag_from_scratch.ipynb 06_agentic_rag_evaluation.ipynb --timeout 60
```

Después de recorrer 04 → 05 → 06, abrir el chat local y seleccionar Agentic RAG.
Una ejecución nativa explícita alternativa es `uv run python scripts/run_agent.py
--local "pregunta"`. Requiere modelos y runtime locales ya preparados; no los descarga.
En `/lab`, comparar primero un único caso dev B2/B4-text con el generador común y
salida 384. Revisar fuentes y coste antes de ampliar la muestra.

## Límites y aceptación

- [x] Baseline conservado y suite sin regresiones conocidas.
- [x] Selección dinámica por LLM mediante contrato; transición comprobada con mocks.
- [x] Segunda búsqueda condicionada por evidencia y caso simulado de insuficiencia.
- [x] Permisos, límites, deduplicación, parada y abstención deterministas.
- [x] Procedencia y referencias estables con trazabilidad entre rondas.
- [x] API/UI independiente, laboratorio, notebooks y tests sin servicios externos.
- [x] Sin atribuir capacidad clínica o verificación semántica no demostrada.
- [ ] Calidad nativa y mejora frente al baseline: pendiente de evaluación explícita.

La implementación funcional y su verificación de software están completadas.
No hay evidencia de que el agente mejore al RAG en documentación real. Un modelo
pequeño puede elegir mal, abstenerse en exceso o agotar el formato/contexto. Los
requisitos y contradicciones propuestos no son una revisión experta. Un timeout no
interrumpe una operación CUDA síncrona; se comprueba al recuperar el control.

El [roadmap](roadmap.md) mantiene CAG, grafos y las líneas originales. La siguiente
fase de frameworks requiere primero un baseline agéntico medido y contratos estables;
no se ha iniciado LangGraph, Knowledge Graph, GraphRAG ni motor de reglas clínicas.

## Corrección posterior · 2026-11-27

Una ejecución nativa de desarrollo finalizó por tiempo: 7,4 s de selección y
219 s en una herramienta fallida. La consulta mencionaba ambos sistemas pero
la acción filtró PI-RADS. El recuperador cargaba el encoder antes de validar esa
incompatibilidad. La traza antigua sólo contiene `tool_failed`, de modo que no
permite reconstruir retrospectivamente la excepción exacta durante la carga.

Se adelanta la validación en el recuperador y el adaptador. El planificador recibe
un código e indicación seguros para corregir el filtro o reformular la consulta;
una petición rechazada no consume una recuperación efectiva. Las trazas distinguen
argumentos rechazados de fallos durante la ejecución. El texto y el badge separan
tiempo agotado/error técnico de evidencia insuficiente. La prueba nativa fallida
no constituye un benchmark de calidad ni se modifica su resultado histórico.

Verificación de la corrección: **241 tests aprobados**, Ruff, sintaxis JS y auditoría
de publicación aprobados. Se añaden nueve regresiones sobre validación previa a la
carga, corrección de acciones, presupuesto de recuperaciones y mensajes de fallo.
Con los índices locales, el filtro incompatible se rechazó en 0,003 s sin cargar
encoder; el control BM25 con `all` recuperó cuatro fuentes de los dos sistemas en
0,129 s. Es un control de recuperación sin GPU ni reranker; no acredita el tiempo
de una respuesta agéntica completa con modelos reales.
