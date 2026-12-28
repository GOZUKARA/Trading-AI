"""Arka plan iş parçacığı: arayüz donmaz. fn(progress_cb, cancel_cb) -> sonuç."""
from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

from app.controller import ControllerError
from app.train import TrainingCancelled

log = logging.getLogger("xauai")


class Worker(QThread):
    progress = Signal(str, float)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None) -> None:
        super().__init__(parent)
        self._fn = fn
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            result = self._fn(lambda stage, frac: self.progress.emit(str(stage), float(frac)), lambda: self._cancel)
        except TrainingCancelled:
            self.failed.emit("İptal edildi.")
        except ControllerError as e:
            self.failed.emit(str(e))
        except Exception as e:                      # beklenmeyen: logla, kullanıcıya sade mesaj
            log.exception("worker hatası")
            self.failed.emit(f"Beklenmeyen hata: {e}")
        else:
            self.done.emit(result)
