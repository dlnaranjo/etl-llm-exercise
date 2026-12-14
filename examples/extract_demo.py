"""Demo ADITIVO: extracción estructurada de recibos + cruce contra el CSV.

Muestra la idea de "la imagen como una fuente de datos más": cada recibo se
convierte en columnas (sale_id, amount, ...) mediante ``VisionExtractTransform``,
que además las **cruza contra el CSV de ventas** y marca como *pendiente de
revisión* lo que no se pudo leer o no coincide. No modifica el demo principal
ni ningún código existente: es un ejemplo independiente.

Genera dos recibos a propósito: uno con el monto correcto (debe cuadrar) y otro
con el monto alterado (debe quedar marcado para revisión).

Real (recomendado, usa tu suscripción vía Claude Code):
    ETLKIT_LLM=cli python -m examples.extract_demo
Simulado (offline): el modo fake no extrae JSON, así que marcará todo a
revisión -- sirve para ver el camino de error, no la extracción real.
    python -m examples.extract_demo
"""
from __future__ import annotations

import dataclasses
import pathlib

import pandas as pd

from etlkit import Pipeline, RunContext, load_settings
from etlkit.connectors import DataFrameExtractor
from etlkit.ai import VisionExtractTransform
from etlkit.ai.client import get_llm
from etlkit.logging_conf import get_logger

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
REC = HERE / "receipts"

MONTO_ALTERADO = 9999.00  # claramente distinto a cualquier venta real del CSV


def generar_recibo(path: pathlib.Path, sale_id, producto, cantidad, monto) -> None:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (480, 220), "white")
    draw = ImageDraw.Draw(img)
    y = 20
    for line in [
        "RECIBO VOPM", f"Venta: {sale_id}", f"Producto: {producto}",
        f"Cantidad: {cantidad}", f"Monto: RD${monto}",
    ]:
        draw.text((20, y), line, fill="black")
        y += 32
    path.parent.mkdir(exist_ok=True)
    img.save(path)


def main() -> None:
    try:
        import PIL  # noqa: F401
    except ImportError:
        print("(pillow no instalado; se omite el demo de extracción)")
        return

    settings = load_settings()
    settings = dataclasses.replace(
        settings, cache_dir=str(HERE / ".etlcache"), registry_path=str(HERE / "etl_runs.db")
    )
    llm = get_llm(settings)

    # El CSV de ventas es la fuente de referencia del cruce.
    ref = pd.read_csv(DATA / "sales.csv", sep=None, engine="python", encoding="utf-8-sig")
    r0, r1 = ref.iloc[0], ref.iloc[1]

    # Recibo 1: monto correcto (debe cuadrar). Recibo 2: monto alterado (debe marcar revisión).
    generar_recibo(REC / "ex_ok.png", r0["sale_id"], "Telefono Gama A", 1, r0["amount"])
    generar_recibo(REC / "ex_bad.png", r1["sale_id"], "Telefono Gama B", 1, MONTO_ALTERADO)

    df = pd.DataFrame({"imagen": [str(REC / "ex_ok.png"), str(REC / "ex_bad.png")]})
    pipe = Pipeline("extraccion-recibos", [
        DataFrameExtractor(df),
        VisionExtractTransform(
            path_column="imagen", fields=["sale_id", "amount"],
            reference=ref, key="sale_id", compare=["amount"],
        ),
    ])
    ctx = RunContext(
        run_id="extract-demo", job_name="extraccion", settings=settings,
        llm=llm, logger=get_logger("extract-demo"),
    )
    out = pipe.run(ctx)

    line = "=" * 74
    print(f"\n{line}\n EXTRACCION ESTRUCTURADA DE RECIBOS + CRUCE CON EL CSV\n{line}")
    print(f"Modo LLM: {settings.llm_mode}")
    print(f"Referencia CSV: {r0['sale_id']}={r0['amount']} | {r1['sale_id']}={r1['amount']}")
    print(f"Recibo 2 alterado a proposito: {r1['sale_id']} con monto {MONTO_ALTERADO} "
          f"(el CSV dice {r1['amount']})\n")
    for _, row in out.iterrows():
        marca = "PENDIENTE DE REVISION" if row["revision_requerida"] else "ok"
        motivo = f"  ({row['revision_motivo']})" if row["revision_motivo"] else ""
        print(f"  {row.get('sale_id')}: monto del recibo = {row.get('amount')} -> {marca}{motivo}")
    print(line)


if __name__ == "__main__":
    main()
