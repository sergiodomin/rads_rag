# Radiology Knowledge RAG Lab

RAG multimodal local para consultar textos, tablas e imágenes documentales
mediante un chat con fuentes verificables. Corpus: **PI-RADS v2.1 (2019)** y
revisiones abiertas de 2026 sobre **BI-RADS v2025** y la **clasificación OMS
de tumores digestivos, 6.ª edición**.
Proyecto experimental, sin validación clínica.

## Arquitectura

```mermaid
flowchart TB
    subgraph sources["Datos de entrada · versiones y SHA-256 registrados"]
        PI["PI-RADS v2.1 · 2019<br/>PDF del manual autorizado"]
        BI["Revisión BI-RADS v2025 · 2026<br/>PDF + XML JATS · acceso abierto"]
        WHO["Revisión OMS digestiva · 6.ª edición<br/>PDF + XML JATS · acceso abierto"]
    end

    subgraph preparation["Preparación local"]
        PDF["Extracción PDF<br/>pypdf / pdfplumber"]
        JATS["Parsing JATS<br/>secciones, filas, encabezados y notas"]
        CHUNKS["Chunks y procedencia · JSONL<br/>PI-RADS: 512 tokens E5 o estructural<br/>BI-RADS: secciones y filas estructuradas"]
        EMB["Encoders y sus tokenizers<br/>Qwen3 Embedding 0.6B · 1024 dimensiones · predeterminado<br/>multilingual-E5-base · 768 dimensiones · alternativa"]
        INDEX["Índices separados por encoder y segmentación<br/>vectores normalizados NumPy + pasajes JSONL"]
        QDRANT["Qdrant persistente local<br/>vectores y metadatos importados del paso 03"]
        REGIONS["Regiones PDF registradas · PDFium<br/>4 recortes PNG + página completa<br/>bbox, leyenda, identidad y hashes"]
        VISINDEX["Índice de regiones<br/>títulos, términos asociados y texto disponible"]
        PI --> PDF --> CHUNKS
        BI --> JATS --> CHUNKS
        WHO --> JATS
        CHUNKS --> EMB --> INDEX
        INDEX -->|"importación opcional"| QDRANT
        PI --> REGIONS
        BI --> REGIONS
        REGIONS --> VISINDEX
    end

    UI["Chat local · HTTP + HTML/CSS/JS<br/>pregunta ES/EN, historial, modo y filtros"]
    POOL["Pool común de evidencias<br/>unión y deduplicación de textos y figuras<br/>hasta 20 candidatos textuales + 4 visuales"]

    subgraph text["Recuperación textual y selección conjunta"]
        SEARCH["Consulta con el encoder seleccionado<br/>coseno + BM25 → RRF<br/>filtros, categorías y plan por sistema"]
        RERANK["Qwen3-Reranker-0.6B · float16 · tokenizer propio<br/>ranking común de representaciones textuales<br/>figuras: título, leyenda, términos y texto PDF; no píxeles"]
        CONTEXT["Selección y presupuesto · hasta 4 fuentes<br/>máximo 1 imagen; resto textos o tablas<br/>fuentes completas, deduplicación y cuotas"]
        SCOPE["Baseline de alcance del laboratorio<br/>campos verificados · sin LLM"]
        LLM["Baseline textual del laboratorio<br/>Qwen3 4B Instruct 2507 · Q4_K_M<br/>Ollama local · tokenizer propio · hasta 512 tokens de salida"]
        CHECK["Controles de citas y respuesta<br/>abstención cuando corresponde"]
        SEARCH --> POOL --> RERANK --> CONTEXT
        POOL -->|"sin reranking"| CONTEXT
        LLM --> CHECK
    end

    subgraph vision["Recuperación de figuras y generador común"]
        VSEARCH["BM25 sobre metadatos de figuras y tablas<br/>candidatos con representación textual"]
        IMAGE["PNG original de la región seleccionada"]
        VLM["Generador común: Qwen3-VL 2B Instruct · Q4_K_M<br/>recibe los textos seleccionados y el PNG, si hay imagen<br/>tokenizer propio + reserva visual · contexto 8192 / salida 384"]
        VCHECK["Comprobación de IDs de cita<br/>lectura visual pendiente de revisión experta"]
        VSEARCH --> POOL
        IMAGE --> VLM --> VCHECK
    end

    UI -->|"recuperar textos y tablas"| SEARCH
    INDEX -->|"BM25 y citas · NumPy como baseline denso"| SEARCH
    QDRANT -->|"ranking denso por coseno"| SEARCH
    UI -->|"recuperar figuras"| VSEARCH
    UI -.->|"pregunta e historial"| VLM
    VISINDEX --> VSEARCH
    REGIONS --> IMAGE
    CONTEXT -->|"imagen seleccionada"| IMAGE
    CONTEXT -->|"textos y tablas seleccionados"| VLM
    ANSWER["Respuesta y fuentes consultables<br/>fragmentos, celdas o imagen original<br/>PDF y región resaltada en su página"]
    SCOPE --> ANSWER
    CHECK --> ANSWER
    VCHECK --> ANSWER
    CONTEXT -->|"modo sólo búsqueda"| ANSWER
    UI -.-> LAB["Laboratorio /lab<br/>controles de contexto, comparación A/B<br/>snapshots, métricas y revisión humana"]
    UI -.-> AGENT["Agentic RAG experimental · /api/agent<br/>LLM selecciona herramientas mediante JSON<br/>2 recuperaciones · 4 herramientas · hasta 5 llamadas LLM"]
    AGENT --> SEARCH
    AGENT --> VSEARCH
    AGENT --> CONTEXT
    AGENT -.-> VLM
    LAB -.->|"índices del baseline textual"| INDEX
    LAB -.-> LLM
    LAB -.-> SCOPE
```

El encoder elegido se usa tanto para indexar los pasajes como para representar la
consulta; sus vectores no se mezclan con los del otro encoder. Encoder, reranker
y generador se cargan por turnos. El chat fusiona candidatos textuales y visuales
y usa un único VLM. El reranker compara el texto asociado a las figuras; el VLM
recibe sus PNGs originales cuando se seleccionan. PDFium (`pypdfium2`) renderiza
las páginas y sus regiones registradas para obtener los recortes; no es detección
automática de todas las figuras. OCR y recuperación mediante embeddings visuales quedan
pendientes. Las citas y las trazas permiten inspeccionar la evidencia, sin certificar
la corrección de la respuesta.

| Componente | Implementación |
|---|---|
| Backend / interfaz | Python 3.12, HTTP estándar, HTML/CSS/JavaScript |
| Extracción PDF | pypdf, pdfplumber; render con pypdfium2 |
| Segmentación | PI-RADS: ventanas de 512 tokens E5 o cortes estructurales. BI-RADS: secciones y filas con encabezados y notas |
| Embeddings | Qwen3 Embedding 0.6B, 1024 dimensiones; alternativa multilingual E5 base, 768 dimensiones |
| Índice y búsqueda | Qdrant local o NumPy, BM25, fusión RRF y categorías tabulares explícitas; hasta 4 pasajes |
| Reranking | Qwen3-Reranker-0.6B local sobre el pool común; figuras representadas por texto asociado; activado por defecto |
| Generador común | Qwen3-VL 2B Instruct, Q4_K_M, servido por Ollama local; texto y PNG original en una única consulta |
| Baseline de laboratorio | Qwen3 4B Instruct 2507, Q4_K_M; alternativa textual y campos de alcance verificados sin LLM |
| Presupuesto del chat | 8192 tokens, hasta 384 de salida, 4 fuentes y máximo 1 imagen de 1008 píxeles por lado; tokenizer propio y reserva visual |
| Reproducibilidad | Dependencias en `uv.lock`; revisiones de modelos y hashes en `data/catalog/` |

La recuperación multilingüe admite consultas en español sobre texto inglés sin
traducción intermedia. Encoder y generador se cargan por turnos para limitar memoria.

## Instalación y preparación

Requisitos del flujo actual: **Windows, Python 3.12, uv y GPU NVIDIA con CUDA**.
La preparación descarga los modelos y el runtime portable de Ollama.

```powershell
git clone https://github.com/sergiodomin/rads_rag.git
cd rads_rag
uv sync --locked --extra embeddings
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Incorporar una copia autorizada del PDF. El catálogo verifica su identidad mediante
SHA-256 y número de páginas. Documentos, modelos e índices se preparan localmente
y no se distribuyen en este repositorio.

```powershell
uv run radiology-rag import pirads-2.1-2019 "C:/ruta/PIRADS-2019.pdf" --authorization-note "Copia autorizada para procesamiento local"
uv run python scripts/prepare_tokenizer.py
uv run radiology-rag process
uv run python scripts/prepare_embedding_models.py
uv run --extra embeddings python scripts/build_chat_index.py
uv run python scripts/prepare_local_ollama.py
uv run python scripts/prepare_local_generator.py
uv run python scripts/prepare_reranker.py
```

Para añadir la revisión BI-RADS:

```powershell
uv run python scripts/prepare_birads_source.py
uv run --extra embeddings python scripts/prepare_birads_index.py
```

Para añadir la revisión abierta de Arends et al. sobre la 6.ª edición de la OMS,
incluida la sección sobre pólipos colorrectales:

```powershell
uv run python scripts/prepare_birads_source.py who-digestive-6-review-2026
uv run --extra embeddings python scripts/prepare_birads_index.py who-digestive-6-review-2026 --device cpu
```

La revisión se indexa por secciones y filas de tabla. El volumen oficial de
IARC figura en el catálogo como referencia. [Revisión CC BY 4.0](https://doi.org/10.1111/his.70116).
Para la recuperación, se añaden equivalentes en inglés de términos colorrectales
conocidos junto a la consulta original.

Preparar las regiones visuales y el generador común antes de abrir el chat:

```powershell
uv run python scripts/prepare_visual_assets.py
uv run python scripts/prepare_vision_generator.py
```

## Uso

```powershell
uv run --locked --extra embeddings radiology-rag chat --open
```

Interfaz en **http://127.0.0.1:8765**, con un filtro por cada corpus incorporado,
selección de encoder y segmentación,
búsqueda documental y respuestas con citas. Configuración mediante `.env` a partir
de [`.env.example`](.env.example); el modo local usa `OLLAMA_NO_CLOUD=1` y no requiere
clave API.

El selector de idioma de respuesta envía español por defecto o inglés al generador
del chat y del agente. La consulta de recuperación conserva el texto de la pregunta.

Para migrar a Qdrant persistente local en un equipo con el paso 03 completado:

~~~powershell
uv sync --locked --extra embeddings --extra qdrant
uv run --locked --extra embeddings --extra qdrant radiology-rag qdrant-import
uv run --locked --extra embeddings --extra qdrant radiology-rag chat --vector-store qdrant --open
~~~

La importación reutiliza los embeddings verificados. El chat consulta Qdrant
para el ranking denso y usa los pasajes JSONL verificados para BM25 y citas.
La base persiste en `output/qdrant-local` y requiere acceso exclusivo de un proceso.
Cierra el chat antes de importar otra ejecución. En equipos con un servidor Qdrant
en loopback (`127.0.0.1:6333`), usa `qdrant-import --server` y
`chat --vector-store qdrant-server`. [Modos del cliente oficial](https://github.com/qdrant/qdrant-client#local-mode).

Laboratorio en **http://127.0.0.1:8765/lab**. Preparar los casos con
`uv run python scripts/prepare_lab_dataset.py`: evaluación de recuperación,
controles de contexto, trazas y revisión humana. [Método y límites](docs/laboratory.md).

El chat selecciona texto, tablas y figuras sin cambiar de modo y muestra las
fuentes enviadas al generador. [Pipeline multimodal](docs/multimodal.md).

## Pruebas de modelos locales

| Vista | Entrada y medida |
|---|---|
| `/model-trial` | Qwen3-VL y MedGemma 2 con las mismas preguntas y fuentes congeladas. Lee `cases.json` y `results.json` desde `output/medgemma2-comparison/`. |
| `/birads-reports` | Clasificación directa de informes mamográficos con categoría de referencia, extracción de citas y métricas por clase. La muestra fija se lee de `benchmark_input.jsonl` y `benchmark_labels.jsonl` en `data/raw/birads-report-benchmark/`. La fuente original está depositada en [Zenodo](https://doi.org/10.5281/zenodo.14827680). |
| `/image-trial` | Visor sincronizado T2, ADC y DWI y estimación PI-RADS con `medgemma2:e4b`. Para los estudios de ejemplo se requiere el subconjunto local de [PI-CAI](https://doi.org/10.5281/zenodo.6624726) en `data/raw/picai/selected/`, con `sample_manifest.json` y las máscaras de glándula. |

`scripts/evaluate_birads_reports.py --prepared-only` ejecuta la muestra fija con
ambos modelos y guarda puntos de reanudación. `scripts/prepare_picai_previews.py`
remuestrea ADC y DWI en T2 y prepara todos los cortes que contienen próstata
para el visor y MedGemma. Los datos y artefactos de evaluación se preparan localmente.

## Agente documental

Modo **Agentic RAG** orquestado con LangGraph: selección de herramientas documentales, recuperación
iterativa acotada y trazas. **Comparar chat y agente** usa la misma consulta y el
generador común de forma secuencial. El baseline mantiene sus endpoints.
El laboratorio añade brazos B0–B4 con el mismo modelo y presupuestos explícitos.
[Arquitectura y API del agente](docs/agentic_rag.md) · [evaluación](docs/agentic_rag_evaluation.md).

```powershell
# Fixture sintética, sin GPU ni servicios:
uv run python scripts/run_agent.py
# Añadir controles draft de desarrollo conservando las referencias y splits originales:
uv run python scripts/prepare_agent_development.py
```

## Estado y límites

- El corpus de PI-RADS usa el manual v2.1. BI-RADS y OMS digestiva usan revisiones
  secundarias de las respectivas ediciones.
- Cuatro regiones visuales registradas; recuperación por metadatos y lectura del PNG seleccionado. OCR y embeddings visuales quedan pendientes.
- CAG y GraphRAG están en el roadmap, sin implementar.
- Se han observado errores de interpretación y atribución. Validar los IDs de cita no garantiza fidelidad semántica; las respuestas requieren contraste con las fuentes.
- Documentos originales, modelos, índices, trazas y `.env` quedan fuera de Git. El repositorio distribuye código, catálogos y plantillas.

## Desarrollo

```powershell
uv run ruff check src tests scripts
uv run pytest -q
uv run python scripts/check_publish.py
# Después de preparar el commit:
uv run python scripts/check_publish.py --staged
```

Los [notebooks](notebooks/) cubren exploración del PDF, parsing, chunking y
recuperación bilingüe. Las anotaciones de evaluación se mantienen en
`data/evaluations/`, fuera de Git; plantilla en [`data/templates/`](data/templates/).

## Documentación

- [Chat y configuración](docs/chat.md)
- [Embeddings y recuperación](docs/embeddings.md)
- [Fuentes documentales](docs/sources.md)
- [Corpus BI-RADS y tratamiento de tablas](docs/birads_sources.md)
- [CAG, GraphRAG y diseño multi-RADS](docs/retrieval_strategies.md)
- [Roadmap de producto y laboratorio](docs/roadmap.md)
- [Laboratorio de evaluación](docs/laboratory.md)
- [Reranking y selección del contexto](docs/reranking.md)
- [RAG multimodal](docs/multimodal.md)
- [Agentic RAG: arquitectura, contratos y herramientas](docs/agentic_rag.md)
- [Evaluación pareada B0–B4](docs/agentic_rag_evaluation.md)
- [Informe Phase 1 y límites de validación](docs/AGENTIC_RAG_PHASE_1_REPORT.md)

Notebooks educativos: **00–03** cubren el RAG; **04–06** introducen salidas
estructuradas, agentes y evaluación. Los nuevos ejemplos usan mocks por defecto;
la ejecución de modelos locales es una opción explícita.
