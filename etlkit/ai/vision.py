"""IA multimodal como paso del pipeline.

``VisionCaptionTransform`` recorre una columna de rutas de imagen, le pide al LLM
una descripción + texto extraído (OCR en lenguaje natural) y agrega el resultado
como una columna nueva. Esto cubre el requisito de "procesar texto, imágenes o
ambos" y muestra cómo integrar datos no estructurados dentro de un ETL tabular.
"""
from __future__ import annotations

import json
import mimetypes
import pathlib
import re
from typing import Dict, List, Optional, Sequence

import pandas as pd

from ..context import RunContext
from ..steps import Transform
from .prompts import CAPTION_PROMPT, CAPTION_SYSTEM


class VisionCaptionTransform(Transform):
    def __init__(
        self,
        path_column: str,
        out_column: str = "descripcion_ia",
        prompt: str = CAPTION_PROMPT,
        limit: Optional[int] = None,
        base_dir: str = "",
        name: str = "VisionCaption",
    ) -> None:
        super().__init__(name)
        self.path_column = path_column
        self.out_column = out_column
        self.prompt = prompt
        self.limit = limit
        self.base_dir = base_dir

    def run(self, data, ctx: RunContext) -> pd.DataFrame:
        out = data.copy()
        captions = []
        processed = 0
        for raw_path in out[self.path_column].tolist():
            if self.limit is not None and processed >= self.limit:
                captions.append(None)
                continue
            path = pathlib.Path(self.base_dir) / str(raw_path) if self.base_dir else pathlib.Path(str(raw_path))
            try:
                image_bytes = path.read_bytes()
                media_type = mimetypes.guess_type(str(path))[0] or "image/png"
                caption = ctx.llm.complete_image(
                    "TASK: caption\n" + CAPTION_SYSTEM, self.prompt, image_bytes, media_type
                )
            except Exception as exc:  # noqa: BLE001 - una imagen mala no tumba el ETL
                caption = f"<error procesando {path.name}: {exc}>"
            captions.append(caption)
            processed += 1
        out[self.out_column] = captions
        ctx.metrics[f"{self.name}.imagenes"] = processed
        return out


# --------------------------------------------------------------------------- #
# Extracción ESTRUCTURADA desde imágenes (recibo -> columnas tabulares)        #
# --------------------------------------------------------------------------- #
EXTRACT_SYSTEM = (
    "Eres un extractor de datos de recibos. Lees la imagen de un recibo y "
    "devuelves SOLO un objeto JSON válido con los campos pedidos, sin texto "
    "extra, sin explicación y sin markdown. Si un campo no aparece, usa null. "
    "Los montos van como número, sin símbolo de moneda ni separador de miles."
)


def _parse_json_obj(text: str) -> dict:
    """Extrae el primer objeto JSON de la respuesta del modelo, tolerante a fences."""
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t).strip()
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end > start:
        t = t[start : end + 1]
    return json.loads(t)


def _valores_iguales(a, b) -> bool:
    """Compara dos valores; números con tolerancia, el resto como texto."""
    if a is None or b is None:
        return a is b
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return str(a).strip().lower() == str(b).strip().lower()


class VisionExtractTransform(Transform):
    """Extrae campos ESTRUCTURADOS de una imagen (recibo) y los agrega como
    columnas, de modo que la imagen se vuelve una fila que puede seguir por el
    mismo pipeline que un CSV (validación, calidad, joins).

    A diferencia de ``VisionCaptionTransform`` (que solo describe en texto
    libre), aquí el resultado son datos tabulares. Además:

    - **Cruza** cada campo de ``compare`` contra una fuente de referencia
      (``reference``, típicamente el CSV de ventas), emparejando por ``key``.
    - Marca cada fila con ``revision_requerida`` (bool) y ``revision_motivo``
      (texto) cuando la extracción falla, el ``key`` no está en la referencia,
      o un valor no coincide. La extracción desde una imagen no es
      determinista como leer un CSV, así que lo dudoso se marca para revisión
      en vez de darse por bueno.

    Es un Transform aparte: no modifica el comportamiento de los existentes.
    """

    def __init__(
        self,
        path_column: str,
        fields: Sequence[str],
        reference: Optional[pd.DataFrame] = None,
        key: str = "sale_id",
        compare: Sequence[str] = ("amount",),
        limit: Optional[int] = None,
        base_dir: str = "",
        name: str = "VisionExtract",
    ) -> None:
        super().__init__(name)
        self.path_column = path_column
        self.fields = list(fields)
        self.key = key
        self.compare = list(compare)
        self.limit = limit
        self.base_dir = base_dir
        # Índice de referencia: key (texto) -> {campo: valor esperado}.
        self._ref: Dict[str, dict] = {}
        if reference is not None and key in reference.columns:
            cols = [c for c in self.compare if c in reference.columns]
            for _, row in reference.iterrows():
                self._ref[str(row[key])] = {c: row[c] for c in cols}

    def _prompt(self) -> str:
        campos = ", ".join(self.fields)
        return (
            "Lee este recibo y extrae estos campos en un objeto JSON: "
            f"{campos}. Responde SOLO el JSON."
        )

    def run(self, data, ctx: RunContext) -> pd.DataFrame:
        filas: List[dict] = []
        procesadas = 0
        for raw_path in data[self.path_column].tolist():
            fila = {f: None for f in self.fields}
            revision, motivos = False, []
            if self.limit is not None and procesadas >= self.limit:
                fila["revision_requerida"] = True
                fila["revision_motivo"] = "no procesada (límite)"
                filas.append(fila)
                continue
            path = pathlib.Path(self.base_dir) / str(raw_path) if self.base_dir else pathlib.Path(str(raw_path))
            try:
                image_bytes = path.read_bytes()
                media_type = mimetypes.guess_type(str(path))[0] or "image/png"
                raw = ctx.llm.complete_image(
                    "TASK: extract\n" + EXTRACT_SYSTEM, self._prompt(), image_bytes, media_type
                )
                datos = _parse_json_obj(raw)
                for f in self.fields:
                    fila[f] = datos.get(f)
            except Exception as exc:  # noqa: BLE001 - una imagen mala no tumba el ETL
                revision = True
                motivos.append(f"no se pudo extraer: {exc}")
                datos = {}

            # Cruce con la fuente de referencia (p. ej. el CSV).
            if self._ref and not revision:
                clave = str(datos.get(self.key))
                ref = self._ref.get(clave)
                if ref is None:
                    revision = True
                    motivos.append(f"{self.key}={clave} no está en la referencia")
                else:
                    for c in self.compare:
                        if c in ref and not _valores_iguales(datos.get(c), ref[c]):
                            revision = True
                            motivos.append(f"{c} del recibo ({datos.get(c)}) != CSV ({ref[c]})")

            fila["revision_requerida"] = revision
            fila["revision_motivo"] = "; ".join(motivos)
            filas.append(fila)
            procesadas += 1

        extra = pd.DataFrame(filas, index=data.index)
        out = pd.concat([data, extra], axis=1)
        ctx.metrics[f"{self.name}.imagenes"] = procesadas
        ctx.metrics[f"{self.name}.para_revision"] = int(extra["revision_requerida"].sum())
        return out
