"""Reintentos con backoff exponencial.

Se usa tanto para pasos del pipeline como para llamadas al LLM (que pueden
fallar por red o rate-limit). ``sleep`` es inyectable para que los tests no
tengan que esperar de verdad.
"""
from __future__ import annotations

import functools
import time
from typing import Callable, Tuple, Type, TypeVar

T = TypeVar("T")


def with_retry(
    *,
    attempts: int = 3,
    base_delay: float = 0.5,
    backoff: float = 2.0,
    exceptions: Tuple[Type[BaseException], ...] = (Exception,),
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorador que reintenta ``fn`` ante las excepciones indicadas.

    El retardo crece como ``base_delay * backoff**(intento-1)``.
    """
    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs) -> T:
            last_exc: BaseException | None = None
            for attempt in range(1, attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    if attempt == attempts:
                        raise
                    sleep(base_delay * (backoff ** (attempt - 1)))
            # Inalcanzable, pero deja el type checker tranquilo.
            assert last_exc is not None
            raise last_exc
        return wrapper
    return decorator
