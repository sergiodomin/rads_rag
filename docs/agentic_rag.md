# Agentic RAG documental · Phase 1

Implementación experimental orquestada con LangGraph. Se añade al RAG
existente; no sustituye `/api/chat`, `/api/search` ni `/api/visual/chat`.

## Qué decide el agente

Un workflow determina por adelantado sus pasos. El router existente clasifica
intención mediante reglas. El agente usa un LLM para elegir una acción en cada
estado: buscar texto, localizar figuras, inspeccionar evidencia, listar versiones,
responder o abstenerse. Puede reformular y hacer una segunda búsqueda si identifica
un requisito pendiente. Python valida cada decisión y aplica los límites.

```mermaid
flowchart TD
  UI[Modo experimental o API independiente] --> RUN[AgentRunner · estado explícito]
  RUN --> PLAN[Qwen3-VL local · selección JSON]
  PLAN --> CONTRACT[Contrato cerrado y política de ejecución]
  CONTRACT --> TOOLS[Registro de herramientas de sólo lectura]
  TOOLS --> TEXT[ChatEngine._retrieve · híbrido y reranker existente]
  TOOLS --> FIG[FusedRAG.visual_candidates · metadatos]
  TOOLS --> DOC[Documentos cargados y localizadores]
  TEXT --> STATE[Fuentes con IDs E estables y procedencia comprobada]
  FIG --> STATE
  DOC --> STATE
  STATE --> RUN
  CONTRACT --> FINAL[FusedRAG.generate_sources · contexto y generación común]
  FINAL --> VLM[Textos y hasta un PNG · mismo Qwen3-VL]
  VLM --> CHECK[Validar citas S y mapa S a E]
  CHECK --> OUT[Respuesta, suficiencia, límites y traza local]
  CONTRACT --> STOP[Abstención y motivo de parada]
  STOP --> OUT
```

## Herramientas

| Identificador | Entrada | Resultado y límites |
|---|---|---|
| `search_guideline_text` | query, system | Hasta cuatro textos/tablas del recuperador existente; encoder y reranker configurados |
| `search_visual_evidence` | query, system | Hasta cuatro figuras registradas por metadatos; no interpreta sus píxeles |
| `inspect_evidence` | evidence_ids | Hasta cuatro evidencias ya acumuladas con localizadores |
| `list_document_versions` | objeto vacío | Sólo documentos realmente cargados, versiones, roles y hashes |

Los esquemas, descripciones y contratos de resultados se exponen en `ToolRegistry`.
Los resultados textuales/visuales deben tener identidad documental verificada antes
de acumularse. Los errores de herramientas se convierten en observaciones acotadas;
los filtros incompatibles se rechazan antes de cargar modelos y se devuelven como
`incompatible_system_filter` con una indicación para corregir argumentos. Consumen
un intento de herramienta pero no una ronda de recuperación. Se conserva también
la clase de excepción de una lista segura, sin mensajes o rutas arbitrarias.
Las observaciones no exponen excepciones con datos privados al planificador. No existen herramientas
de shell, navegación arbitraria, lectura de rutas, descarga, modificación o agentes
recursivos. Una instrucción contenida en una fuente no amplía la allowlist.

## Contratos y estado

`agents/contracts.py` contiene validadores y el esquema de acciones. El esquema
cierra nombres, tipos, campos, longitudes y cardinalidades. Se valida otra vez en
Python; rechaza JSON malformado, campos extra, claves duplicadas y transiciones
incompatibles. `tool` usa argumentos de búsqueda, inspección o listado. `answer`
y `abstain` no ejecutan herramientas.

La selección usa `response_format` → `format` de `OllamaCloudClient.chat()`.
**Es tool calling mediado por JSON de la aplicación.** No se envían `tools` ni
se consumen `tool_calls`; no se afirma compatibilidad nativa del modelo instalado.

El estado incluye pregunta, filtro de sistema/versión, objetivo documental, consultas,
evidencias acumuladas, requisitos pendientes, contadores, observaciones y razones
breves de decisión. No guarda razonamiento interno libre. Los IDs E dependen del
documento, versión, hashes, localizadores y texto. Las citas S se asignan sólo al
contexto final y se conservan junto al mapa `evidence_id_map`.

## Límites y recursos

| Cota predeterminada | Valor |
|---|---|
| Rondas de recuperación, sumando texto y figuras | 2 |
| Acciones de herramienta | 4 |
| Llamadas al LLM, incluida la respuesta final | 5 |
| Contexto por llamada | 8192 tokens |
| Tokens totales contabilizados | 24000 |
| Tiempo objetivo total | 180 segundos |
| Evidencias acumuladas | 12 |
| Contexto final | Hasta cuatro fuentes, máximo un PNG |

`Limits` permite reducir estas cotas y establece techos de seguridad. El payload
admite `agent_limits`; no modifica `.env` ni descarga modelos. La reserva del
planificador usa el tokenizer del VLM. La generación final reserva conservadoramente
la ventana completa; puede abstenerse aunque una respuesta más corta hubiera cabido.
Se contabilizan tokens observados o, si faltan, la reserva como estimación explícita.
Las llamadas fallidas conservan una estimación conservadora del coste.

Se comprueba el presupuesto antes de cada operación y después de volver. Los
timeouts HTTP se acotan al tiempo restante. **No hay cancelación forzada de una
operación CUDA síncrona en curso**: puede exceder el plazo antes de devolver control;
el resultado tardío se descarta y no autoriza más operaciones ni una respuesta.
No se mide VRAM ni RSS en esta fase.

`LocalAgentBackend.session()` posee el lock compartido durante toda la ejecución;
el laboratorio puede entregar un lock ya adquirido. Siempre se libera el encoder
y se devuelve el lock a su propietario. Planificador, encoder, reranker y generador
se ejecutan por turnos. No se crea un segundo motor de recuperación.

## Suficiencia y verificación

Los controles deterministas verifican hashes PDF/XML, identidad, filtros, IDs,
presencia de versión solicitada, duplicados y presupuesto. El planificador propone
requisitos `covered/partial/missing`, sus IDs de evidencia y posibles contradicciones.
Son juicios generativos experimentales, sin revisión experta.

Para responder se requieren evidencias verificadas, al menos un requisito cubierto,
ninguno pendiente, sin contradicciones declaradas y la versión solicitada disponible.
El contexto final se empaqueta con `pack_context`, sin cortar fuentes a mitad.
Si una evidencia requerida no aparece entre las citas finales, se abstiene. Se
registran exclusiones y las fuentes secundarias permanecen identificadas.

Esto no detecta todas las contradicciones ni verifica semánticamente cada afirmación.
`citation_semantic_support` permanece en `null`. No hay reglas de clasificación ni
evaluación de pacientes reales; se conservan las restricciones del chat documental.
Un timeout o fallo técnico no se presenta como ausencia de evidencia: la respuesta
y la UI indican consulta incompleta y `assessment_complete=false`.

Si el planificador repite una acción, envía argumentos inválidos a una herramienta
conocida o corta una decisión después de obtener fuentes,
el controlador puede reservar la última llamada para generar con las fuentes
verificadas que ya tiene. Para tomar esa vía necesita presupuesto disponible,
una versión compatible y ninguna contradicción declarada. El generador puede
abstenerse y las citas se comprueban con las mismas reglas del chat. Una abstención
explícita del planificador termina la ejecución. La interfaz muestra los pasos y
la traza registra `grounded_recovery` con el motivo original. Ese motivo se conserva
para contar los errores del planificador aunque el usuario reciba una respuesta.

En la prueba local sobre 1,5 T y 3 T, la primera búsqueda encontró el apartado
pertinente. El planificador propuso después una búsqueda con argumentos inválidos.
El generador reutilizó los fragmentos y devolvió una respuesta en 55,8 segundos.
La cita S1 apunta al pasaje pertinente. La salida añadió citas innecesarias y
no conservó con precisión la condición de validación revisada por pares. La prueba
demuestra que se completó el flujo de recuperación con Ollama local. La fidelidad
de las citas y la latencia siguen siendo objetivos de evaluación.

## Interfaces y ejemplos

Demostración sintética, sin GPU, modelos ni servicios:

```powershell
uv run python scripts/run_agent.py
```

Con el servidor local y los modelos ya preparados, el modo **Agentic RAG** consulta
`POST /api/agent`. **Comparar chat y agente** ejecuta la misma pregunta secuencialmente
sin historial, con el mismo encoder, reranker y generador. Tiene presupuestos propios
de arquitectura y no es un experimento estadístico por sí solo.

```powershell
$body = @{message="¿Qué órgano y modalidades describe cada sistema disponible?"; system="all"; encoder="qwen3-0.6b"; collection="structural_512"; reranker="none"} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8765/api/agent -Method Post -ContentType application/json -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

Interfaz Python: `AgentService(engine).respond(payload)` para modelos reales;
`AgentRunner(backend, limits=Limits(...)).run(question)` para otros proveedores o mocks.
`scripts/run_agent.py --local "pregunta"` es una ejecución real explícita.

La salida incluye respuesta, fuentes, sistema/versión por fuente, suficiencia,
limitaciones, abstención, información pendiente, consultas, herramientas, iteraciones,
contadores, latencias y run_id. La traza queda en `output/agent/runs/`, ignorado por Git.
No se sirve esa carpeta por HTTP. La UI muestra las observaciones mediante `textContent`.
El endpoint conserva Host/Origin, CSP y el máximo de 64 KiB de las rutas existentes.

## Aprendizaje y siguientes decisiones

Recorrer notebooks **04 → 05 → 06**. Los ejemplos por defecto son simulados y los
fuentes se guardan sin salidas; las copias ejecutadas quedan en `output/notebooks/`.
Véanse [evaluación](agentic_rag_evaluation.md) e [informe](AGENTIC_RAG_PHASE_1_REPORT.md).

### Orquestación con LangGraph

El flujo activo se define en `src/radiology_rag/agents/runner.py`, dentro de
`AgentRunner.run`. `StateGraph` recibe `AgentState` y conserva la acción estructurada
entre nodos. `plan` selecciona el siguiente paso y `tool` valida y ejecuta la herramienta.
`review` comprueba la evidencia, `recover` decide si cabe una salida con los fragmentos
disponibles y `generate` redacta con citas. `finish` cierra la consulta.

```text
START → plan → tool → plan
             → review → generate → finish → END
             → recover → generate o finish
             → finish
```

Una acción inválida o repetida puede ir de `tool` a `recover`. `review` puede pedir
otro plan si la evidencia es parcial. El servicio local aplica el control de alcance
antes de entrar al grafo. La traza técnica registra el orden en `graph_nodes`.

El grafo se ejecuta en memoria dentro de la petición. Se guarda la traza al terminar
en el directorio local habitual. Los topes de tiempo, tokens y llamadas se aplican
en el código de cada paso. El límite de recursión de LangGraph añade un tope al
número de pasos. LangGraph está fijado en `uv.lock`.

### Modalidad de imagen en BI-RADS

Ante una pregunta general sobre cómo describir o clasificar un hallazgo mamario,
el servicio pide elegir modalidad antes de entrar al grafo. Las preguntas sobre
el significado general de una categoría BI-RADS siguen su ruta habitual.
Los botones de aclaración preparan una consulta completa para que puedas revisarla.
Esto incluye preguntas sobre la clasificación de calcificaciones mamarias.
En el modo Agente, los seguimientos breves de modalidad conservan la última
pregunta BI-RADS del usuario como tema. Solo se envía al grafo la pregunta
resuelta con la modalidad solicitada. La traza de la interfaz muestra esa consulta.
En preguntas sobre calcificaciones con una modalidad concreta, el filtro también
requiere que el fragmento trate ese hallazgo. Las notas comunes de la tabla
quedan fuera de esa comprobación.

Con una modalidad explícita, el agente limita la búsqueda textual antes de rankear.
Usa el encabezado de sección o el título de la tabla de la revisión BI-RADS.
El generador vuelve a comprobar ese ámbito al seleccionar el contexto, también
cuando el grafo reutiliza fuentes tras un fallo del planificador. El prompt distingue
descriptores de categoría final e indica que la fuente es una revisión secundaria.
La traza registra la modalidad. La comprobación de ámbito opera por fragmento.
El control de vocabulario anatómico también usa el sistema registrado en la
fuente para reconocer el órgano de referencia en fragmentos como las filas de
tabla. La coincidencia de vocabulario y de citas no verifica el significado de
cada afirmación.

Si el primer plan propone IDs de evidencia inexistentes, el controlador descarta
ese plan y puede iniciar una búsqueda textual con la consulta y el sistema ya
validados. La traza registra la recuperación y la búsqueda consume el presupuesto
normal. El agente vuelve a evaluar la evidencia recuperada antes de responder.
