# Práctica 07 · Primera comparación real

El 28 de noviembre de 2026 se ejecutaron dos casos de desarrollo en `/lab`.
En cada caso, B2 hizo una búsqueda y una generación. B4-text pudo elegir sus
herramientas y el momento de responder. Ambos usaron los mismos índices,
BM25 sin reranker, modalidad textual, Qwen3-VL 2B local y `equal_total`.
Las cifras incluyen el trabajo de cada brazo y corresponden a un solo lote.

| Caso | Brazo | Tiempo | Llamadas LLM | Resultado observado |
|---|---|---:|---:|---|
| Comparación PI-RADS / BI-RADS | B2 | 8,75 s | 1 | Encontró todas las referencias anotadas. La respuesta confundió el órgano de BI-RADS y salió en inglés. |
| Comparación PI-RADS / BI-RADS | B4-text | 12,84 s | 2 | Encontró las mismas anclas anotadas en su primera búsqueda. Propuso responder con suficiencia parcial y el controlador se abstuvo. |
| Periodo orbital de Marte | B2 | 6,02 s | 1 | Presentó como respuesta un fragmento irrelevante de PI-RADS. |
| Periodo orbital de Marte | B4-text | 12,89 s | 2 | Se detuvo por acción o contrato inválido. El control esperaba una abstención por falta de evidencia. |

En la comparación entre sistemas, el agente dio por necesaria evidencia visual
para una petición textual y trató la revisión secundaria como fuente oficial
en su justificación. El recall de su primera búsqueda fue 1,0 y el recall de
contexto final fue 0 porque el controlador bloqueó la generación. Comparar sólo
el recall final ocultaría que el problema ocurrió después de recuperar.

Este lote sirve para practicar diagnóstico y formular regresiones concretas.
Dos casos en borrador no permiten estimar la calidad general de ninguno de los
brazos. El lote tampoco mide la latencia del encoder ni del reranker.

Abre el [notebook 07](../notebooks/07_rag_vs_agent_practice.ipynb) desde VS Code.
En el mismo equipo, asigna `RUN_ID = "ca33ad424a614175bdb011d17ab12417"` para
revisar el lote guardado. `RUN_LOCAL = True` inicia un lote nuevo contra el
servidor ya arrancado. El material de cada caso y las salidas se guardan bajo
`output/lab/` en local.

En la web puedes abrir `/lab`, seleccionar un caso de desarrollo y marcar B2 y
B4-text. Desmarca «Sólo recuperación». Selecciona BM25 después de marcar los
brazos, deja el reranking apagado y ejecuta el lote. Prueba después el caso de
campos magnéticos para observar si una segunda búsqueda añade evidencia nueva.
