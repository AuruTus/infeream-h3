"""H3 image probing, autotuning, and isolated workers."""

from importlib.machinery import SourceFileLoader
from types import CodeType, ModuleType
from typing import Optional


class _WorkerLoader(SourceFileLoader):
    def __init__(self, name: str, path: str, legacy_name: str) -> None:
        super().__init__(name, path)
        self._legacy_name = legacy_name

    def get_code(self, fullname: str) -> Optional[CodeType]:
        return super().get_code(
            self.name if fullname == self._legacy_name else fullname
        )


def _allow_legacy_runpy(worker: ModuleType, legacy_name: str) -> None:
    # runpy uses the shared module's spec after a legacy import, but still
    # calls get_code with the legacy name. Resolve it to the canonical source.
    spec = worker.__spec__
    if spec is not None and spec.origin is not None:
        loader = _WorkerLoader(spec.name, spec.origin, legacy_name)
        spec.loader = worker.__loader__ = loader
