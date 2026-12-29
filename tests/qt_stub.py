"""PySide6 TAKLİDİ (yalnızca bu makinede Qt yokken, bağlantı/mantık testi için). Gerçek Qt davranışını DOĞRULAMAZ.
Sıkıdır: listelenmemiş bir yöntem çağrılırsa AttributeError verir (yazım hatalarını yakalar)."""
import sys
import types
from pathlib import Path


class _Bound:
    def __init__(self):
        self.cbs = []

    def connect(self, cb):
        self.cbs.append(cb)

    def emit(self, *a):
        for cb in list(self.cbs):
            cb(*a)


class Signal:
    def __init__(self, *types):
        self.name = None

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        return obj.__dict__.setdefault("_sig_" + self.name, _Bound())


class Obj:
    METHODS = ()

    def __init__(self, *a, **k):
        self.calls = []

    def __getattr__(self, name):
        if name.startswith("_") or name == "calls":
            raise AttributeError(name)
        allowed = set()
        for c in type(self).__mro__:
            allowed |= set(getattr(c, "METHODS", ()))
        if name in allowed:
            return lambda *a, **k: self.calls.append((name, a, k))
        raise AttributeError(f"{type(self).__name__}: stub'da tanımsız yöntem {name!r}")


class QObject(Obj):
    METHODS = ("setParent",)


class QWidget(QObject):
    METHODS = ("setLayout", "show", "resize", "setWindowTitle", "setStyleSheet", "setToolTip")

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._enabled, self._visible = True, True

    def setEnabled(self, v): self._enabled = bool(v)
    def isEnabled(self): return self._enabled
    def setVisible(self, v): self._visible = bool(v)
    def isVisible(self): return self._visible


class QLabel(QWidget):
    METHODS = ("setWordWrap", "setAlignment")

    def __init__(self, text="", *a):
        super().__init__()
        self._text, self.pixmap = text, None

    def setText(self, t): self._text = t
    def text(self): return self._text
    def setPixmap(self, p): self.pixmap = p
    def setMovie(self, m): self.movie = m


class QPushButton(QWidget):
    clicked = Signal()

    def __init__(self, text="", *a):
        super().__init__()
        self._text = text

    def setText(self, t): self._text = t
    def text(self): return self._text


class QCheckBox(QWidget):
    toggled = Signal(bool)

    def __init__(self, text="", *a):
        super().__init__()
        self._text, self._on = text, False

    def isChecked(self): return self._on

    def setChecked(self, v):
        v = bool(v)
        if v != self._on:
            self._on = v
            self.toggled.emit(v)


class QLineEdit(QWidget):
    textChanged = Signal(str)
    METHODS = ("setPlaceholderText", "setReadOnly")

    class EchoMode:
        Normal, Password = 0, 2

    def __init__(self, *a):
        super().__init__()
        self._text, self.echo = "", 0

    def setText(self, t):
        self._text = str(t)
        self.textChanged.emit(self._text)

    def text(self): return self._text
    def setEchoMode(self, m): self.echo = m


class _Spin(QWidget):
    METHODS = ("setRange", "setSuffix", "setDecimals", "setSingleStep")

    def __init__(self, *a):
        super().__init__()
        self._v = 0

    def setValue(self, v): self._v = v
    def value(self): return self._v


class QSpinBox(_Spin):
    pass


class QDoubleSpinBox(_Spin):
    pass


class QComboBox(QWidget):
    def __init__(self, *a):
        super().__init__()
        self.items, self._i = [], 0

    def addItems(self, items): self.items += list(items)
    def currentText(self): return self.items[self._i] if self.items else ""
    def currentIndex(self): return self._i
    def setCurrentIndex(self, i): self._i = i


class QProgressBar(QWidget):
    METHODS = ("setRange",)

    def __init__(self, *a):
        super().__init__()
        self._v = 0

    def setValue(self, v): self._v = v
    def value(self): return self._v


class QTextEdit(QWidget):
    METHODS = ("setReadOnly",)

    def __init__(self, *a):
        super().__init__()
        self._t = ""

    def setPlainText(self, t): self._t = t
    def toPlainText(self): return self._t
    def append(self, t): self._t += "\n" + t


class QTabWidget(QWidget):
    def __init__(self, *a):
        super().__init__()
        self.tabs, self.idx = [], 0

    def addTab(self, w, title): self.tabs.append((w, title))
    def setCurrentIndex(self, i): self.idx = i


class QTableWidgetItem(Obj):
    def __init__(self, text=""):
        super().__init__()
        self._t = text

    def text(self): return self._t


class _Header(Obj):
    METHODS = ("setStretchLastSection",)


class QAbstractItemView(QWidget):
    class EditTrigger:
        NoEditTriggers = 0


class QTableWidget(QAbstractItemView):
    METHODS = ("setRowCount", "setColumnCount", "setHorizontalHeaderLabels", "setEditTriggers")

    def __init__(self, *a):
        super().__init__()
        self.cells = {}

    def horizontalHeader(self): return _Header()
    def setItem(self, r, c, item): self.cells[(r, c)] = item
    def item(self, r, c): return self.cells.get((r, c))


class QGroupBox(QWidget):
    def __init__(self, *a):
        super().__init__()


class _Layout(Obj):
    METHODS = ("addStretch", "setContentsMargins")

    def __init__(self, *a):
        super().__init__()
        self.items = []

    def addWidget(self, w): self.items.append(w)
    def addLayout(self, l): self.items.append(l)
    def insertLayout(self, i, l): self.items.insert(i, l)
    def addRow(self, *a): self.items.append(a)


class QVBoxLayout(_Layout):
    pass


class QHBoxLayout(_Layout):
    pass


class QFormLayout(_Layout):
    pass


class QMessageBox(QWidget):
    class StandardButton:
        Yes, No = 0x4000, 0x10000
    log = []
    question_answer = StandardButton.No

    @staticmethod
    def critical(parent, title, text): QMessageBox.log.append(("critical", title, text))
    @staticmethod
    def information(parent, title, text): QMessageBox.log.append(("information", title, text))
    @staticmethod
    def warning(parent, title, text): QMessageBox.log.append(("warning", title, text))

    @staticmethod
    def question(parent, title, text):
        QMessageBox.log.append(("question", title, text))
        return QMessageBox.question_answer


class QFileDialog(QWidget):
    next_path = ""

    @staticmethod
    def getOpenFileName(parent, caption, directory, filt): return (QFileDialog.next_path, "")


class QDialog(QWidget):
    class DialogCode:
        Rejected, Accepted = 0, 1

    def __init__(self, *a):
        super().__init__()
        self.result_code = None

    def accept(self): self.result_code = 1
    def reject(self): self.result_code = 0
    def exec(self): return self.result_code or 0


class _StatusBar(Obj):
    def __init__(self):
        super().__init__()
        self.msg = ""

    def showMessage(self, m): self.msg = m


class QMainWindow(QWidget):
    def __init__(self, *a):
        super().__init__()
        self._sb, self.central = _StatusBar(), None

    def setCentralWidget(self, w): self.central = w
    def statusBar(self): return self._sb


class _Clip:
    text = ""

    def setText(self, t): _Clip.text = t


class QApplication(QObject):
    def __init__(self, argv=None): super().__init__()
    def exec(self): return 0

    @staticmethod
    def clipboard(): return _Clip()


class QThread(QObject):
    finished = Signal()

    def __init__(self, parent=None):
        super().__init__()
        self._running = False

    def start(self):
        self._running = True
        self.run()                      # TAKLİT: eşzamanlı çalışır
        self._running = False
        self.finished.emit()

    def isRunning(self): return self._running
    def wait(self): return True
    def quit(self): pass


class QTimer(QObject):
    timeout = Signal()

    def __init__(self, *a):
        super().__init__()
        self.interval, self.active = 0, False

    def setInterval(self, ms): self.interval = ms
    def start(self): self.active = True
    def stop(self): self.active = False


class QUrl:
    @staticmethod
    def fromLocalFile(p): return "file:///" + str(p)


class Qt:
    class AlignmentFlag:
        AlignCenter = 0x84

    class TransformationMode:
        SmoothTransformation = 1


class QPixmap(Obj):
    def __init__(self, path=""):
        super().__init__()
        self.path = str(path)

    def isNull(self): return not Path(self.path).exists()
    def scaledToWidth(self, w, mode): return self


class QMovie(Obj):
    METHODS = ()

    def __init__(self, path=""):
        super().__init__()
        self.path, self.started = str(path), False

    def start(self): self.started = True


class QDesktopServices:
    opened = []

    @staticmethod
    def openUrl(url): QDesktopServices.opened.append(url)


def install():
    mods = {"PySide6": types.ModuleType("PySide6")}
    mods["PySide6"].__stub__ = True
    spec = {"QtCore": dict(QThread=QThread, QTimer=QTimer, QUrl=QUrl, Qt=Qt, Signal=Signal, QObject=QObject),
            "QtGui": dict(QPixmap=QPixmap, QMovie=QMovie, QDesktopServices=QDesktopServices),
            "QtWidgets": {k: v for k, v in globals().items() if k.startswith("Q") and k not in ("QObject",) or k == "QObject"}}
    for name, attrs in spec.items():
        m = types.ModuleType("PySide6." + name)
        m.__dict__.update(attrs)
        mods["PySide6." + name] = m
        setattr(mods["PySide6"], name, m)
    sys.modules.update(mods)


def ensure() -> bool:
    """GERÇEK PySide6 varsa True. Yoksa taklidi kurar (bir kez) ve False döner. Taklit kurulduktan sonra da doğru cevap verir."""
    mod = sys.modules.get("PySide6")
    if mod is not None:
        return not getattr(mod, "__stub__", False)
    try:
        import PySide6  # noqa: F401
        return True
    except ImportError:
        install()
        return False
