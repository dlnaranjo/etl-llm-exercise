"""Cliente LLM: una interfaz, tres implementaciones.

- ``LLMClient``      -> el contrato (Protocol) que usa todo el resto.
- ``FakeLLM``        -> determinista y offline. Es el default sin API key, así
                        que el proyecto corre entero sin red ni costo.
- ``AnthropicClient``-> implementación real con el SDK de Anthropic.
- ``CachingLLM``     -> envoltura que cachea respuestas en disco (ahorra costo y
                        hace el demo reproducible).

Que la lógica (perfilado, calidad, visión) dependa del *Protocol* y no de un
proveedor concreto es la pieza de buena práctica clave: cambiar de modelo/proveedor
no toca nada aguas arriba, y los tests inyectan un cliente falso.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import pathlib
import subprocess
import tempfile
from typing import List, Optional, Protocol, runtime_checkable

from ..exceptions import LLMError
from ..retry import with_retry


@runtime_checkable
class LLMClient(Protocol):
    def complete(self, system: str, user: str, *, max_tokens: Optional[int] = None) -> str: ...

    def complete_image(
        self, system: str, prompt: str, image_bytes: bytes, media_type: str,
        *, max_tokens: Optional[int] = None,
    ) -> str: ...


# --------------------------------------------------------------------------- #
# LLM simulado (offline)                                                       #
# --------------------------------------------------------------------------- #
def _task_of(system: str) -> str:
    first = system.splitlines()[0] if system else ""
    return first[5:].strip().lower() if first.startswith("TASK:") else ""


def _columns_in(text: str) -> List[str]:
    cols: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("- "):
            name = line[2:].split(" (")[0].strip()
            if name:
                cols.append(name)
    return cols


class FakeLLM:
    """Respuestas deterministas, útiles para correr y testear sin API key."""

    model = "fake"
    _OFFLINE = "(LLM simulado — conecta una API key para una respuesta rica)\n"

    def complete(self, system: str, user: str, *, max_tokens: Optional[int] = None) -> str:
        task = _task_of(system)
        if task == "profile":
            cols = _columns_in(user)
            dic = "\n".join(f"- {c}: columna '{c}'." for c in cols[:8])
            return (
                self._OFFLINE
                + f"El dataset gira en torno a: {', '.join(cols[:6]) or 's/d'}. "
                "Sirve para análisis descriptivo y control de calidad.\n"
                "Diccionario (aprox.):\n" + dic
            )
        if task == "anomalies":
            lines = [l for l in user.splitlines() if l.strip().startswith("[")]
            highs = [l for l in lines if l.lower().startswith("[alta")]
            body = "\n".join(f"- {l} -> revisar y corregir en origen." for l in lines[:10])
            return (
                self._OFFLINE
                + f"Se detectaron {len(lines)} hallazgos ({len(highs)} de severidad alta). "
                "Prioriza integridad referencial, valores negativos y duplicados.\n" + body
            )
        if task == "drift":
            lines = [l for l in user.splitlines() if l.strip().startswith("-")]
            return self._OFFLINE + "Cambios de esquema:\n" + "\n".join(lines[:10])
        return self._OFFLINE + user[:200]

    def complete_image(self, system, prompt, image_bytes, media_type, *, max_tokens=None) -> str:
        return (
            self._OFFLINE
            + f"Imagen {media_type} de {len(image_bytes)} bytes — "
            "descripción no disponible en modo simulado."
        )


# --------------------------------------------------------------------------- #
# Cliente real (Anthropic)                                                     #
# --------------------------------------------------------------------------- #
class AnthropicClient:
    """Implementación real con el SDK oficial ``anthropic``.

    Reintenta solo errores transitorios (conexión, rate-limit, 5xx) y trata el
    ``stop_reason == "refusal"`` como un ``LLMError`` claro en vez de devolver
    texto vacío.
    """

    def __init__(self, model: str, max_tokens: int) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depende del entorno
            raise LLMError(
                "El modo 'anthropic' necesita el paquete 'anthropic' "
                "(pip install anthropic) o usa ETLKIT_LLM=fake."
            ) from exc
        self._anthropic = anthropic
        self._client = anthropic.Anthropic()  # lee ANTHROPIC_API_KEY del entorno
        self.model = model
        self.max_tokens = max_tokens
        self._retry_on = tuple(
            e for e in (
                getattr(anthropic, "APIConnectionError", None),
                getattr(anthropic, "RateLimitError", None),
                getattr(anthropic, "InternalServerError", None),
            ) if e is not None
        ) or (Exception,)

    def _create(self, **kwargs):
        call = with_retry(attempts=3, exceptions=self._retry_on)(self._client.messages.create)
        return call(**kwargs)

    def _text(self, system: str, content, max_tokens: Optional[int]) -> str:
        resp = self._create(
            model=self.model,
            max_tokens=max_tokens or self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
        )
        if getattr(resp, "stop_reason", None) == "refusal":
            raise LLMError(f"El modelo rechazó la solicitud: {getattr(resp, 'stop_details', None)}")
        return "".join(
            getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text"
        ).strip()

    def complete(self, system: str, user: str, *, max_tokens: Optional[int] = None) -> str:
        return self._text(system, user, max_tokens)

    def complete_image(self, system, prompt, image_bytes, media_type, *, max_tokens=None) -> str:
        b64 = base64.standard_b64encode(image_bytes).decode("ascii")
        content = [
            {"type": "image",
             "source": {"type": "base64", "media_type": media_type, "data": b64}},
            {"type": "text", "text": prompt},
        ]
        return self._text(system, content, max_tokens)


# --------------------------------------------------------------------------- #
# Cliente real vía el CLI de Claude Code (sin API key)                        #
# --------------------------------------------------------------------------- #
class ClaudeCLIClient:
    """Cliente real que usa el CLI de Claude Code en vez del API HTTP.

    Pensado para cuando no se puede llegar al API de Anthropic directamente
    (por restricciones de red, por ejemplo) pero sí se tiene Claude Code
    instalado y con sesión iniciada. Invoca ``claude -p ... --output-format
    json`` como subproceso:

    - ``complete`` (narración, perfilado, calidad): pasa el prompt directo.
    - ``complete_image`` (recibos): escribe los bytes a un archivo temporal y
      deja que Claude lo lea con su herramienta de lectura (permiso acotado a
      esa carpeta); equivale a mandar la imagen al modelo.

    Implementa el mismo Protocol ``LLMClient``, así que se enchufa en
    ``get_llm`` como un modo más sin tocar nada aguas arriba. El binario se
    busca en este orden: ``ETLKIT_CLAUDE_BIN``, el ``claude`` del PATH, o el
    que instala la app de escritorio en Windows. Requiere ``claude /login``
    hecho una vez.
    """

    _EXT = {
        "image/png": ".png", "image/jpeg": ".jpg", "image/jpg": ".jpg",
        "image/gif": ".gif", "image/webp": ".webp", "image/bmp": ".bmp",
    }

    def __init__(self, model: str = "", max_tokens: int = 0, timeout: int = 180) -> None:
        self.model = model or "claude-code-cli"
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._exe: Optional[str] = None  # resuelto perezosamente en el primer uso

    def _resolve_exe(self) -> str:
        if self._exe:
            return self._exe
        import glob
        import shutil

        cand = os.getenv("ETLKIT_CLAUDE_BIN") or shutil.which("claude")
        if not cand:
            local = os.getenv("LOCALAPPDATA", "")
            if local:
                hits = glob.glob(os.path.join(local, "Claude-Data", "**", "claude.exe"), recursive=True)
                if hits:
                    cand = max(hits, key=os.path.getmtime)
        if not cand:
            raise LLMError(
                "No encontré el CLI de Claude Code. Instálalo y haz login, o "
                "define ETLKIT_CLAUDE_BIN con la ruta al ejecutable 'claude'."
            )
        self._exe = cand
        return cand

    def _run(self, prompt: str, system: str, extra_args: Optional[List[str]] = None) -> str:
        args = [self._resolve_exe(), "-p", prompt, "--output-format", "json"]
        if system:
            args += ["--append-system-prompt", system]
        if self.model and self.model != "claude-code-cli":
            args += ["--model", self.model]
        if extra_args:
            args += extra_args

        def call() -> str:
            try:
                proc = subprocess.run(
                    args, capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=self.timeout,
                )
            except subprocess.TimeoutExpired as exc:  # transitorio: reintentable
                raise LLMError(f"claude CLI no respondió en {self.timeout}s") from exc
            if proc.returncode != 0:
                raise LLMError(
                    f"claude CLI falló (exit {proc.returncode}): "
                    f"{(proc.stderr or proc.stdout or '')[:400]}"
                )
            data = json.loads(proc.stdout)
            if data.get("is_error"):
                raise LLMError(f"claude CLI devolvió error: {data.get('result')}")
            return (data.get("result") or "").strip()

        return with_retry(attempts=2, exceptions=(LLMError,))(call)()

    def complete(self, system: str, user: str, *, max_tokens: Optional[int] = None) -> str:
        return self._run(user, system)

    def complete_image(self, system, prompt, image_bytes, media_type, *, max_tokens=None) -> str:
        ext = self._EXT.get(media_type, ".png")
        tmpdir = tempfile.mkdtemp(prefix="etlkit_img_")
        img = pathlib.Path(tmpdir) / ("imagen" + ext)
        try:
            img.write_bytes(image_bytes)
            full = (
                f"{prompt}\n\nLa imagen está en esta ruta local; ábrela con tu "
                f"herramienta de lectura y analízala: {img}"
            )
            return self._run(full, system, extra_args=["--allowedTools", "Read", "--add-dir", tmpdir])
        finally:
            try:
                img.unlink()
                os.rmdir(tmpdir)
            except OSError:
                pass


# --------------------------------------------------------------------------- #
# Caché en disco (envuelve a cualquier cliente)                               #
# --------------------------------------------------------------------------- #
class CachingLLM:
    def __init__(self, inner: LLMClient, cache_dir: str) -> None:
        self.inner = inner
        self.cache_dir = cache_dir
        self.model = getattr(inner, "model", "unknown")
        os.makedirs(cache_dir, exist_ok=True)

    def _path(self, *parts: object) -> str:
        h = hashlib.sha256()
        for part in parts:
            h.update(repr(part).encode("utf-8"))
            h.update(b"\x00")
        return os.path.join(self.cache_dir, h.hexdigest()[:24] + ".txt")

    def _cached(self, path: str, produce) -> str:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                return fh.read()
        value = produce()
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(value)
        return value

    def complete(self, system: str, user: str, *, max_tokens: Optional[int] = None) -> str:
        path = self._path("complete", self.model, system, user, max_tokens)
        return self._cached(path, lambda: self.inner.complete(system, user, max_tokens=max_tokens))

    def complete_image(self, system, prompt, image_bytes, media_type, *, max_tokens=None) -> str:
        digest = hashlib.sha256(image_bytes).hexdigest()
        path = self._path("image", self.model, system, prompt, digest, media_type, max_tokens)
        return self._cached(
            path,
            lambda: self.inner.complete_image(
                system, prompt, image_bytes, media_type, max_tokens=max_tokens
            ),
        )


def get_llm(settings) -> LLMClient:
    """Fábrica: arma el cliente según la config y lo envuelve en caché."""
    if settings.llm_mode == "anthropic":
        base: LLMClient = AnthropicClient(settings.model, settings.max_tokens)
    elif settings.llm_mode == "cli":
        base = ClaudeCLIClient(settings.model, settings.max_tokens)
    else:
        base = FakeLLM()
    if settings.cache_dir:
        return CachingLLM(base, settings.cache_dir)
    return base
