# Evaluación de Agentic RAG

## Fidelidad por afirmación

Con Ollama local iniciado, ejecutar `uv run python scripts/check_claim_judge.py`.
El script presenta cuatro afirmaciones sintéticas con sus citas. El modelo distingue
respaldo, ámbito equivocado y evidencia insuficiente. En los dos primeros veredictos,
Python exige el ID correcto y comprueba que la cita literal aparece en el pasaje.
Las etiquetas se excluyen del prompt. El informe local guarda modelo, digest,
veredictos y tiempos en `output/lab/claim_judge_synthetic.json`.
Para revisar una afirmación de una ejecución guardada, usa `--run <id> --claim
"<afirmación>" --source S1`. La revisión recibe la primera consulta registrada y
el fragmento textual citado. Ejecuta el juez con el chat inactivo para evitar
solapar cargas del modelo.

Esta prueba calibra un juez experimental fuera del chat. Las citas de una respuesta
siguen sujetas a las comprobaciones de procedencia y de ámbito. Verificar una cita
literal prueba su presencia, y el respaldo de la afirmación requiere revisar el
significado. El conjunto sintético permite probar el método sin datos personales.

En el primer piloto, Qwen3-VL 2B acertó tres de cuatro etiquetas. Reconoció las dos
confusiones de ámbito y el caso respaldado. Clasificó como ámbito incorrecto un
caso cuya cita omitía la información necesaria. Cada evaluación tardó entre
5,1 y 5,8 segundos. El tamaño del conjunto sólo permite comprobar el método.

## Hipótesis y controles

H1: una recuperación adicional guiada por requisitos pendientes aumenta la cobertura
de preguntas compuestas. H2: el coste adicional puede superar ese beneficio en
preguntas simples. H3: una allowlist y una política determinista mantienen las
acciones dentro de sus permisos aunque fallen las decisiones generativas.

Las pruebas de software contrastan H3 y las transiciones; no prueban H1/H2 en
documentación real. Las métricas sobre referencias draft no demuestran eficacia clínica.

| Brazo nuevo | Condición en la API | Interpretación |
|---|---|---|
| B0 | `common_no_context` | Mismo VLM sin contexto, control de conocimiento previo |
| B1 | `common_reference_context` | Mismo VLM con evidencia draft de referencia, sin recuperador |
| B2 | `common_text` | Pipeline común con sólo textos/tablas |
| B3 | `common_multimodal` | Pipeline común con texto y regiones visuales |
| B4-text | `agentic_text` | Agente con búsqueda textual; sin herramientas visuales efectivas |
| B4-multimodal | `agentic_multimodal` | Agente con búsqueda textual/visual y un PNG máximo |

`retrieval_only`, `no_context`, `reference_context`, `retrieved_context` y `product`
mantienen significado y nombres históricos. `product` sigue siendo el baseline
textual con campos de alcance cuando corresponda. No se etiqueta como B3.
Los lotes históricos y los nuevos se ejecutan por separado.

Para aislar arquitectura, comparar B2/B4-text y B3/B4-multimodal con el mismo
Qwen3-VL registrado, corpus, encoder, reranker, ventana y salida. Los brazos nuevos
usan búsqueda híbrida o BM25, 20 candidatos por búsqueda y contexto padre. Temperatura 0 y salida
384 del perfil común. Las configuraciones incompatibles se rechazan, no se ignoran.

## Dos estrategias de recursos

`comparison_strategy=equal_total`: mismas cotas configuradas de tiempo, tokens y
llamadas para ambos brazos. El baseline sigue haciendo una sola generación; igualdad
de límites no significa igualdad de consumo efectivo. El agente debe reservar dentro
del total todas sus decisiones y la respuesta final.

`architecture_specific`: el baseline dispone de una ventana de tokens y una llamada;
el agente usa sus cotas propias, por defecto 24000 tokens y cinco llamadas. Contexto,
modelo y salida por generación se mantienen. Se publica el coste adicional observado,
sin atribuir una mejora sólo al nombre de la arquitectura.

El máximo del lote sigue siendo **12 llamadas potenciales**. Cada condición agéntica
cuenta su máximo completo; un caso B2+B4 reserva hasta seis llamadas. Cancelar el lote
impide más tareas y se comprueba entre acciones del agente. No se mata una GPU en curso.

## Dataset y desarrollo

Las **48 consultas originales permanecen intactas**, con sus grupos, splits y estados
de revisión. `prepare_agent_development.py` añade tres controles draft sólo en dev:
sistema ambiguo, versiones sin especificar y comparación de un manual no incorporado.
El dataset local pasa a 51 consultas, revisión 2. La operación es idempotente.

La plantilla pública `agent_development.v1.json` define además una selección de
13 consultas de desarrollo: preguntas directas, multisección, multifuente, tabulares,
control visual histórico y los nuevos controles. No contiene transcripciones del manual.
El campo `agent_development_ids` permite seleccionar ese subconjunto en el dataset;
el laboratorio muestra los casos nuevos bajo el filtro dev. No es un nuevo test.

Los fallos históricos de reranking y de flechas de diagramas son diagnósticos de
desarrollo. El antiguo tipo `image_unavailable` describe ausencia en la ruta textual:
no debe usarse como etiqueta de abstención correcta para una ruta multimodal actual.
Por ello ese proxy no se calcula para B3/B4-multimodal. La referencia necesita revisión
específica de modalidad antes de calcular calidad visual.

No se ajustan prompts con test ni se marcan referencias como revisadas automáticamente.
Los controles nuevos no tienen evidencia positiva ni respuesta normativa: el motivo
en borrador se registra como una expectativa de alcance/ambigüedad, no como gold clínico.

## Métricas y observaciones

- Recall de evidencia y cobertura anotada en el contexto final; recall acumulado
  y número de evidencias nuevas por ronda. Se reutiliza `evidence_matches`.
- MRR y ganancia de evidencia nueva del laboratorio existente.
- Precisión de recuperación: `null` con anotaciones positivas incompletas.
- Requisitos cubiertos/parciales/pendientes: juicio del modelo etiquetado experimental.
- IDs de cita válidos; soporte semántico: `null` hasta revisión independiente.
- Proxies de abstención apropiada/excesiva frente a referencias draft, con los límites
  de modalidad indicados; no son una valoración clínica.
- Motivo de parada, agotamiento de presupuesto, acciones inválidas, herramientas,
  llamadas al LLM, tokens de entrada/salida y tokens estimados cuando faltan datos.
- Latencia por herramienta y llamada, latencia total y cotas por arquitectura.
  No se ha incorporado telemetría VRAM/RSS ni un benchmark de recursos.

Los resultados conservan observaciones por acción y fuentes por iteración. Las
trazas de `output/agent` y los registros de `output/lab` son locales e ignorados.
La UI del chat permite inspeccionar consultas, evidencia, suficiencia y métricas;
`/lab` permite comparar lotes y revisar afirmaciones. Se renderizan como texto seguro.

## Reproducibilidad y drift

Cada lote guarda dataset y hash, configuración, catálogos documentales, perfiles de
modelos/encoder/reranker, runs de índices, runtime y hashes de código. La ampliación
añade módulos agénticos, catálogos, revisión Git y estado del árbol. Los hashes de los
artefactos del índice permiten rastrear su preparación; no se regeneran automáticamente.
Si faltan metadatos Git, se registra desconocido. No se cambia un resultado histórico
para hacerlo coincidir con código actual.

Los registros son pareables por case_id. Antes de comparar, comprobar que fuente,
modelo, modalidad, configuración y política de presupuesto coinciden. La UI no impone
por sí sola independencia estadística ni garantiza que dos lotes sean comparables.

## Cómo recorrerlo

1. Ejecutar `uv run python scripts/run_agent.py`: fixture explícitamente sintética.
2. Recorrer notebooks 04–06 con sus flags reales desactivados.
3. Preparar controles dev con `uv run python scripts/prepare_agent_development.py`.
4. En `/lab`, seleccionar un caso dev y B2/B4-text, el generador común, salida 384,
   BM25/20/padre, sin reranker, y una estrategia. B3/B4-multimodal se compara por separado.
   El [notebook práctico 07](../notebooks/07_rag_vs_agent_practice.ipynb) permite iniciar
   un lote y revisar las respuestas, el coste y las trazas por caso.
5. Ejecutar el lote sólo cuando se quiera realizar inferencia real. Revisar fallos
   y fuentes antes de interpretar promedios; registrar coste junto a cobertura.

No se ha ejecutado un benchmark nativo de estas condiciones durante la implementación.
Los únicos resultados de cobertura nuevos son de fixtures construidas para probar
transiciones y cálculos, no una mejora observada en RADS.
