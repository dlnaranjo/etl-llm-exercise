# etlkit — Gestor de procesos ETL con integración de IA

Ejercicio de diseño e implementación: un **gestor de procesos ETL** (Extract,
Transform, Load) en Python, con ejemplos de ejecución, integrado con un **modelo
de lenguaje (LLM)** que aporta valor real sobre los datos: describe datasets,
detecta y explica anomalías, explica cambios de esquema (*drift*) y procesa
imágenes dentro del pipeline.

Corre **sin API key ni internet** (modo simulado), y con una sola variable de
entorno pasa a usar el LLM real. Así quien lo revisa puede ejecutarlo en 30
segundos y a costo cero.

---

## 1. Qué pide el enunciado y cómo lo resuelve

| Requisito del enunciado | Dónde está |
|---|---|
| Diseñar e implementar un gestor de procesos ETL en Python | `etlkit/` (manager, pipeline, steps, connectors) |
| Mostrar ejemplos de ejecución | `examples/run_demo.py` (demo end-to-end, 6 secciones) |
| Integrar un LLM vía API | `etlkit/ai/client.py` (SDK de Anthropic) con interfaz agnóstica |
| Procesar texto, imágenes o ambos | texto (perfilado, anomalías) + imágenes (`ai/vision.py`) |
| Integración útil e ingeniosa | descripción automática + **detección determinista / explicación con IA** + *drift* |
| Buenas prácticas | tipado, tests, logging, config, reintentos, caché, separación de capas |
| Creatividad en la integración | el LLM narra y prioriza; el código mide. Privacidad por diseño. |

---

## 2. Arquitectura

```
          ┌─────────────────────────────────────────────┐
          │                ETLManager                    │   gestor de procesos
          │  · registra jobs y sus dependencias (DAG)    │
          │  · orden topológico + detección de ciclos    │
          │  · reintentos, logging, registro de corridas │
          └───────────────┬─────────────────────────────┘
                          │ ejecuta
               ┌──────────▼──────────┐
               │       Pipeline       │   Extract → Transform* → Load*
               └──────────┬──────────┘
        ┌────────────┬────┴────┬───────────────┐
        ▼            ▼         ▼               ▼
    Extract      Transform    Load       (IA como paso)
   CSV/SQLite   limpieza/    CSV/SQLite   VisionCaption
                coerción/join
                          │  (sobre el df final, post-carga)
                          ▼
               ┌─────────────────────┐
               │   Capa de IA (ai/)   │   profiler · quality · drift · vision
               │     └── LLMClient ───┼──→ FakeLLM | AnthropicClient | CachingLLM
               └─────────────────────┘
                          │  deja rastro de cada corrida
                          ▼
               ┌─────────────────────┐
               │ RunRegistry (SQLite) │   estado + esquema por corrida
               └─────────────────────┘
```

**Decisión de diseño central:** todo depende de abstracciones, no de
implementaciones. Un `Step` no sabe de dónde salen los datos; la capa de IA no
sabe qué proveedor de LLM hay detrás (`LLMClient` es un `Protocol`). Eso hace el
código testeable (se inyectan dobles) y extensible (agregar un extractor o
cambiar de modelo no toca nada aguas arriba).

---

## 3. Cómo ejecutarlo

```bash
pip install -r requirements.txt      # o: make install

# Demo completo en modo simulado (sin API key, sin red):
python -m examples.run_demo          # o: make demo

# Tests:
python -m pytest -q                  # o: make test

# Con IA real (SDK de Anthropic):
export ANTHROPIC_API_KEY=sk-ant-...
ETLKIT_LLM=anthropic python -m examples.run_demo   # o: make demo-ai
```

Toda la configuración es por entorno (ver `.env.example`): modo del LLM, modelo,
tope de tokens, redacción de PII y carpeta de caché.

---

## 4. El gestor de procesos

- **`Pipeline`** encadena pasos `Extract → Transform* → Load*`. Valida en
  construcción que empiece por un `Extract` (fallar temprano y claro).
- **`ETLManager`** registra pipelines como *jobs* con dependencias y los corre en
  **orden topológico**, detectando **ciclos** y dependencias faltantes. En el demo,
  `ingest_sales` depende de `ingest_products` porque necesita el catálogo de
  productos ya cargado en el almacén para cruzarlo.
- **`RunRegistry`** (SQLite) guarda cada corrida: estado, duración, filas de
  salida, error, métricas y un *snapshot* del esquema. Habilita auditoría e
  historial, y alimenta la detección de *drift*.
- **Reintentos** con backoff (`retry.py`) tanto en pasos como en llamadas al LLM.
- **Logging** estructurado y métricas por paso en el `RunContext`.

---

## 5. La integración con IA (lo ingenioso)

El LLM se usa en **cuatro** puntos, y en todos aplica el mismo principio:

> **El código mide; el LLM narra.** Lo determinista (contar nulos, detectar
> duplicados, outliers por IQR, integridad referencial) lo hace Python: es exacto,
> barato y reproducible. El LLM solo entra donde es fuerte: **explicar, priorizar
> y describir en lenguaje natural**. Nunca se le pide hacer aritmética.

1. **Descripción automática del dataset** (`ai/profiler.py`): genera un párrafo de
   negocio + un mini diccionario de datos a partir del esquema y estadísticas.
2. **Detección + explicación de anomalías** (`ai/quality.py`): las reglas
   encuentran los problemas; el LLM los explica, los prioriza por impacto y sugiere
   una acción para cada uno.
3. **Explicación de *drift* de esquema** (`ai/quality.py` + registro): compara el
   esquema actual contra la última corrida buena y el LLM explica qué cambió y si
   es riesgoso.
4. **Visión / multimodal** (`ai/vision.py`): un paso del pipeline que describe
   imágenes (p. ej. recibos) y extrae su texto, integrando datos no estructurados
   en un ETL tabular.

Además, buenas prácticas que suman puntos:

- **Privacidad por diseño:** al LLM solo se le manda esquema + estadísticas + una
  muestra pequeña, y las columnas que parecen **PII** (email, teléfono, cédula…)
  se **enmascaran** antes de salir del proceso (`redact_pii`).
- **Offline-first:** sin API key, un `FakeLLM` determinista deja correr todo. Ideal
  para CI, para quien revisa, y para tests.
- **Caché en disco** (`CachingLLM`): respuestas idénticas no se repiten → menos
  costo y resultados reproducibles.
- **Costo/modelo:** por defecto `claude-opus-5-5`; para volumen alto conviene
  `claude-haiku-5-5` (mucho más barato). Se cambia con `ETLKIT_MODEL`.

---

## 6. Buenas prácticas aplicadas

- Separación de capas y responsabilidad única (core / connectors / ai).
- Programación contra interfaces (`Step` ABC, `LLMClient` Protocol) → inyección de
  dependencias y testabilidad.
- Tipado estático (`from __future__ import annotations`, type hints).
- Jerarquía de excepciones propia; errores envueltos por fase del ETL.
- Configuración centralizada e inmutable por entorno.
- Reintentos con backoff; manejo explícito del `refusal` del modelo.
- Logging estructurado + métricas por paso.
- Idempotencia del almacén (`if_exists="replace"`) y registro de corridas.
- Tests con `pytest` (17 casos) usando dobles, sin red ni API key.

---

## 7. Estructura del proyecto

```
etlkit/
  config.py        Settings por entorno (inmutable)
  context.py       RunContext (id de corrida, logger, llm, artefactos, métricas)
  exceptions.py    jerarquía de errores
  retry.py         reintentos con backoff (inyectable para tests)
  logging_conf.py  logging
  steps.py         Step / Extract / Transform / Load (abstracciones)
  pipeline.py      Pipeline (encadena pasos, envuelve errores por fase)
  registry.py      RunRegistry (historial de corridas en SQLite)
  manager.py       ETLManager (DAG, orden topológico, ejecución, tracking)
  connectors/      extract.py · transform.py · load.py (I/O y limpieza)
  ai/
    client.py      LLMClient (Protocol) + FakeLLM + AnthropicClient + CachingLLM
    prompts.py     plantillas de prompt
    profiler.py    descripción + diccionario de datos (con redacción de PII)
    quality.py     detección determinista + explicación + drift
    vision.py      VisionCaptionTransform (imágenes como paso del pipeline)
examples/
  data/            products.csv · sales.csv (con anomalías inyectadas)
  run_demo.py      demo end-to-end
tests/             test_core.py · test_quality.py · test_ai.py
```

---

## 8. Salida de ejemplo (modo simulado, recortada)

```
1) GESTOR DE PROCESOS ETL - corriendo el DAG
   plan de ejecución: ingest_products -> ingest_sales
   [ok] job 'ingest_products' -> 5 filas
   [ok] job 'ingest_sales'    -> 15 filas

3) DETECCION Y EXPLICACION DE ANOMALIAS (IA)
  [alta]  valor_negativo/amount: 1 valores negativos (ej: -299.0)
  [alta]  integridad_referencial/product_id: 1 fuera del catálogo (ej: P999)
  [media] valores_faltantes/quantity: 2 nulos (13%)
  [media] outlier/amount: 1 valor por encima de 710 (regla IQR) (ej: 99999.0)
  ...
  (el LLM resume, prioriza y sugiere acciones sobre estos hallazgos)

4) DRIFT DE ESQUEMA vs la ultima corrida (IA)
  - nueva columna: canal · nueva columna: descuento · columna eliminada: region

6) HISTORIAL DE CORRIDAS (registro SQLite)
  a76c2a98e86a  ingest_sales     success  filas=15  0.01s
  22f52b4e4852  ingest_products  success  filas=5   0.01s
```

Con `ETLKIT_LLM=anthropic` las secciones 2–5 traen texto redactado por el modelo
real en lenguaje natural; el esqueleto y los números no cambian.

---

## 9. Ideas para extender (y para conversar en la entrevista)

- Programar jobs (cron / Airflow) y disparadores por evento.
- *LLM-as-a-transform* para datos sucios: estandarizar categorías de texto libre,
  mapear nombres de columnas, extraer entidades.
- Umbrales de calidad que **fallen** el job (quality gates) si una métrica se pasa.
- Validación de contrato de datos con `pydantic` por fila.
- Backend configurable (CSV, SQLite, Parquet, Postgres) detrás del mismo `Load`.
- Observabilidad: exportar métricas/trazas; costo por corrida.
- Para prompts críticos: *structured outputs* del proveedor en vez de parsear texto.
