"""Demo end-to-end de etlkit.

Corre un DAG de dos jobs (productos -> ventas), y luego usa el LLM para:
  (2) describir el dataset en lenguaje natural,
  (3) explicar y priorizar las anomalías detectadas por reglas,
  (4) explicar el drift de esquema contra la corrida anterior,
  (5) extraer datos de imágenes (recibos) a columnas, cruzarlos contra el CSV
      y pasarlos por las mismas reglas de calidad.

Por defecto corre en modo simulado (sin API key). Para IA real:
    ETLKIT_LLM=anthropic ANTHROPIC_API_KEY=sk-ant-... python -m examples.run_demo
o, usando el CLI de Claude Code (suscripción, sin API key):
    ETLKIT_LLM=cli python -m examples.run_demo
"""
from __future__ import annotations

import dataclasses
import json
import mimetypes
import pathlib
import re
import sqlite3
import sys
from functools import partial

import pandas as pd

from etlkit import ETLManager, Pipeline, load_settings
from etlkit.connectors import (
    Coerce,
    CSVExtractor,
    DataFrameExtractor,
    DropDuplicates,
    FunctionTransform,
    SQLiteLoader,
)
from etlkit.ai import profile_dataset, quality_report
from etlkit.ai.quality import detect_drift, explain_drift

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
WAREHOUSE = HERE / "warehouse.db"


def banner(title: str) -> None:
    line = "=" * 74
    print(f"\n{line}\n {title}\n{line}")


def join_products(df: pd.DataFrame, ctx) -> pd.DataFrame:
    """Transform que cruza ventas con el catálogo de productos del almacén.

    Modela una dependencia real entre jobs: para cruzar, la tabla de productos
    ya tiene que estar cargada (por eso 'ingest_sales' depende de 'ingest_products').
    """
    with sqlite3.connect(WAREHOUSE) as conn:
        products = pd.read_sql_query(
            "SELECT product_id, product_name, category FROM products", conn
        )
    merged = df.merge(products, on="product_id", how="left")
    ctx.metrics["ventas_sin_producto"] = int(merged["product_name"].isna().sum())
    return merged


def build_manager():
    settings = load_settings()
    # Mantener los artefactos del demo dentro de examples/.
    settings = dataclasses.replace(
        settings,
        registry_path=str(HERE / "etl_runs.db"),
        cache_dir=str(HERE / ".etlcache"),
    )
    mgr = ETLManager(settings=settings)

    products_job = Pipeline("ingest_products", [
        CSVExtractor(str(DATA / "products.csv")),
        DropDuplicates(subset=["product_id"]),
        SQLiteLoader(str(WAREHOUSE), "products"),
    ])
    sales_job = Pipeline("ingest_sales", [
        CSVExtractor(str(DATA / "sales.csv")),
        Coerce(numeric=["quantity", "amount"], datetime=["date"]),
        DropDuplicates(),                       # quita la fila repetida S0011
        FunctionTransform(join_products, name="JoinProductos"),
        SQLiteLoader(str(WAREHOUSE), "sales"),
    ])
    mgr.register(products_job)
    mgr.register(sales_job, depends_on=["ingest_products"])
    return mgr, settings


def print_findings(findings) -> None:
    if not findings:
        print("  (sin hallazgos)")
        return
    for f in findings:
        print(f"  {f.as_line()}")


# --- El recibo como UNA FUENTE DE DATOS MÁS -------------------------------- #
# La extracción no necesita una clase propia: es una función normal envuelta en
# FunctionTransform, igual que el join de productos. Así el recibo entra al
# pipeline como cualquier otra fuente: se extrae a columnas, se cruza contra el
# CSV de ventas y pasa por las mismas reglas de calidad.
EXTRACT_SYSTEM = (
    "Eres un extractor de datos de recibos. Devuelves SOLO un objeto JSON "
    "válido con los campos pedidos, sin texto extra ni markdown. Si un campo "
    "no aparece, usa null. Los montos van como número, sin símbolo de moneda."
)
EXTRACT_CAMPOS = ["sale_id", "product_id", "quantity", "amount"]


def _json_obj(text: str) -> dict:
    """Extrae el primer objeto JSON de la respuesta del modelo (tolera fences)."""
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t).strip()
    ini, fin = t.find("{"), t.rfind("}")
    if ini != -1 and fin > ini:
        t = t[ini:fin + 1]
    return json.loads(t)


def _igual(a, b) -> bool:
    """Compara dos valores: números con tolerancia, el resto como texto."""
    if a is None or b is None:
        return a is b
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return str(a).strip().lower() == str(b).strip().lower()


def extraer_recibos(df, ctx):
    """FunctionTransform: lee cada imagen de recibo y saca sus campos a columnas."""
    prompt = "Lee este recibo y extrae estos campos en JSON: " + ", ".join(EXTRACT_CAMPOS) + ". Responde SOLO el JSON."
    filas = []
    for raw in df["imagen"].tolist():
        path = pathlib.Path(str(raw))
        fila = {c: None for c in EXTRACT_CAMPOS}
        fila["extraccion_ok"] = True
        try:
            media = mimetypes.guess_type(str(path))[0] or "image/png"
            datos = _json_obj(ctx.llm.complete_image(
                "TASK: extract\n" + EXTRACT_SYSTEM, prompt, path.read_bytes(), media))
            for c in EXTRACT_CAMPOS:
                fila[c] = datos.get(c)
        except Exception as exc:  # noqa: BLE001 - un recibo ilegible no tumba el ETL
            fila["extraccion_ok"] = False
        filas.append(fila)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(filas)], axis=1)


def cruzar_con_ventas(df, ctx, ventas):
    """FunctionTransform: cruza el monto del recibo contra el CSV de ventas y
    agrega 'revision_requerida'/'revision_motivo' cuando no se pudo leer o no
    coincide (leer de una imagen no es tan confiable como leer un CSV)."""
    ref = {str(r["sale_id"]): r["amount"] for _, r in ventas.iterrows()}
    req, motivo = [], []
    for _, row in df.iterrows():
        motivos = []
        if not row.get("extraccion_ok", True):
            motivos.append("no se pudo leer el recibo")
        else:
            sid = str(row.get("sale_id"))
            if sid not in ref:
                motivos.append(f"sale_id {sid} no está en ventas")
            elif not _igual(row.get("amount"), ref[sid]):
                motivos.append(f"monto del recibo ({row.get('amount')}) != CSV ({ref[sid]})")
        req.append(bool(motivos))
        motivo.append("; ".join(motivos))
    out = df.copy()
    out["revision_requerida"] = req
    out["revision_motivo"] = motivo
    ctx.metrics["recibos.para_revision"] = int(sum(req))
    # 'extraccion_ok' es una marca interna; no es un dato del recibo.
    return out.drop(columns=["extraccion_ok"], errors="ignore")


def recibos_demo(ctx, ventas_df, product_ids) -> None:
    """El recibo entra al ETL como una fuente más: se extrae a columnas, se cruza
    con el CSV y pasa por las mismas reglas de calidad. Se genera uno correcto y
    otro con el monto alterado a propósito para ver la marca de revisión."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("  (pillow no instalado; se omite la parte de recibos)")
        return

    rec_dir = HERE / "receipts"
    rec_dir.mkdir(exist_ok=True)
    v0, v1 = ventas_df.iloc[0], ventas_df.iloc[1]
    recibos = [
        (rec_dir / "rec_ok.png",  v0["sale_id"], v0.get("product_id"), 1, v0["amount"]),
        (rec_dir / "rec_rev.png", v1["sale_id"], v1.get("product_id"), 1, 9999.00),  # monto alterado
    ]
    for path, sid, pid, qty, monto in recibos:
        img = Image.new("RGB", (480, 220), "white")
        draw = ImageDraw.Draw(img)
        y = 20
        for line in ["RECIBO VOPM", f"Venta: {sid}", f"Producto: {pid}", f"Cantidad: {qty}", f"Monto: RD${monto}"]:
            draw.text((20, y), line, fill="black")
            y += 32
        img.save(path)

    recibos_df = Pipeline("ingest_recibos", [
        DataFrameExtractor(pd.DataFrame({"imagen": [str(p) for p, *_ in recibos]})),
        FunctionTransform(extraer_recibos, name="ExtraerRecibos"),
        FunctionTransform(partial(cruzar_con_ventas, ventas=ventas_df), name="CruzarConVentas"),
    ]).run(ctx)

    print("Filas sacadas del recibo (ya como datos tabulares, igual que el CSV):")
    for _, row in recibos_df.iterrows():
        estado = "PENDIENTE DE REVISION" if row["revision_requerida"] else "ok"
        extra = f"  ({row['revision_motivo']})" if row["revision_motivo"] else ""
        print(f"  {row.get('sale_id')}: monto={row.get('amount')}, producto={row.get('product_id')} -> {estado}{extra}")

    # Las MISMAS reglas de calidad del CSV, ahora sobre lo extraído del recibo.
    report = quality_report("recibos", recibos_df, ctx, keys=["sale_id"],
                            amount_cols=["amount"], ref_sets={"product_id": product_ids})
    print("\nReglas de calidad sobre los recibos extraídos:")
    print_findings(report["findings"])


def main() -> None:
    mgr, settings = build_manager()

    banner("1) GESTOR DE PROCESOS ETL - corriendo el DAG")
    results = mgr.run_all()
    sales_df, sales_ctx = results["ingest_sales"]
    products_df, _ = results["ingest_products"]
    product_ids = set(products_df["product_id"])

    banner("2) DESCRIPCION AUTOMATICA DEL DATASET (IA)")
    print(profile_dataset("sales", sales_df, sales_ctx))

    banner("3) DETECCION Y EXPLICACION DE ANOMALIAS (IA)")
    report = quality_report(
        "sales", sales_df, sales_ctx,
        keys=["sale_id"],
        amount_cols=["amount"],
        ref_sets={"product_id": product_ids},
    )
    print("Hallazgos deterministas:")
    print_findings(report["findings"])
    print("\nExplicacion del LLM:")
    print(report["explanation"])

    banner("4) DRIFT DE ESQUEMA vs la ultima corrida (IA)")
    hist = mgr.registry.history("ingest_sales", limit=1)
    prev_schema = json.loads(hist[0].schema_json) if hist and hist[0].schema_json else {}
    drifted = sales_df.rename(columns={"region": "canal"}).assign(descuento=0.0)
    cur_schema = {str(c): str(t) for c, t in drifted.dtypes.items()}
    drift = detect_drift(prev_schema, cur_schema)
    print("Cambios detectados:", drift or "ninguno")
    print(explain_drift("sales", drift, sales_ctx))

    banner("5) EL RECIBO COMO FUENTE DE DATOS - extraer, cruzar con el CSV y validar")
    recibos_demo(sales_ctx, sales_df, product_ids)

    banner("6) HISTORIAL DE CORRIDAS (registro SQLite)")
    for rec in mgr.registry.history(limit=10):
        dur = f"{rec.duration:.2f}s" if rec.duration else "-"
        print(f"  {rec.run_id}  {rec.job:<16} {rec.status:<8} filas={rec.rows_out}  {dur}")

    print(f"\nModo LLM: {settings.llm_mode}  |  modelo: {settings.model}")
    if settings.llm_mode == "fake":
        print("Tip: para IA real -> ETLKIT_LLM=anthropic ANTHROPIC_API_KEY=... python -m examples.run_demo")


if __name__ == "__main__":
    main()
