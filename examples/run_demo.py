"""Demo end-to-end de etlkit.

Corre un DAG de dos jobs (productos -> ventas), y luego usa el LLM para:
  (2) describir el dataset en lenguaje natural,
  (3) explicar y priorizar las anomalías detectadas por reglas,
  (4) explicar el drift de esquema contra la corrida anterior,
  (5) describir imágenes (recibos) dentro de un paso del pipeline.

Por defecto corre en modo simulado (sin API key). Para IA real:
    ETLKIT_LLM=anthropic ANTHROPIC_API_KEY=sk-ant-... python -m examples.run_demo
o, usando el CLI de Claude Code (suscripción, sin API key):
    ETLKIT_LLM=cli python -m examples.run_demo
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import sqlite3
import sys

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
from etlkit.ai import VisionCaptionTransform, profile_dataset, quality_report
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


def vision_demo(ctx) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("  (pillow no instalado; se omite el demo de visión)")
        return

    rec_dir = HERE / "receipts"
    rec_dir.mkdir(exist_ok=True)
    receipts = [
        ("rec_S0001.png", ["RECIBO VOPM", "Venta: S0001",
                           "Producto: Telefono Gama A", "Monto: RD$199.99"]),
        ("rec_S0003.png", ["RECIBO VOPM", "Venta: S0003",
                           "Producto: Telefono Gama B", "Monto: RD$299.00"]),
    ]
    rows = []
    for fname, lines in receipts:
        img = Image.new("RGB", (480, 220), "white")
        draw = ImageDraw.Draw(img)
        y = 20
        for line in lines:
            draw.text((20, y), line, fill="black")
            y += 32
        img.save(rec_dir / fname)
        rows.append({"sale_id": lines[1].split(": ")[1], "imagen": str(rec_dir / fname)})

    pipe = Pipeline("captions", [
        DataFrameExtractor(pd.DataFrame(rows)),
        VisionCaptionTransform(path_column="imagen", out_column="descripcion_ia"),
    ])
    result = pipe.run(ctx)
    for _, row in result.iterrows():
        print(f"  {row['sale_id']}: {str(row['descripcion_ia'])[:140]}")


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

    banner("5) IA MULTIMODAL - describir imagenes (recibos) dentro del ETL")
    vision_demo(sales_ctx)

    banner("6) HISTORIAL DE CORRIDAS (registro SQLite)")
    for rec in mgr.registry.history(limit=10):
        dur = f"{rec.duration:.2f}s" if rec.duration else "-"
        print(f"  {rec.run_id}  {rec.job:<16} {rec.status:<8} filas={rec.rows_out}  {dur}")

    print(f"\nModo LLM: {settings.llm_mode}  |  modelo: {settings.model}")
    if settings.llm_mode == "fake":
        print("Tip: para IA real -> ETLKIT_LLM=anthropic ANTHROPIC_API_KEY=... python -m examples.run_demo")


if __name__ == "__main__":
    main()
