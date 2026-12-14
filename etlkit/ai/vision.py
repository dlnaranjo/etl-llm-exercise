"""IA multimodal como paso del pipeline.

``VisionCaptionTransform`` recorre una columna de rutas de imagen, le pide al LLM
una descripción + texto extraído (OCR en lenguaje natural) y agrega el resultado
como una columna nueva. Esto cubre el requisito de "procesar texto, imágenes o
ambos" y muestra cómo integrar datos no estructurados dentro de un ETL tabular.
"""
from __future__ import annotations

import mimetypes
import pathlib
from typing import Optional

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
