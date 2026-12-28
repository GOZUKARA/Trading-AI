# -*- mode: python ; coding: utf-8 -*-
# PyInstaller tarifi: XauAI.exe (pencereli, konsolsuz). Klasör modu: daha hızlı açılır, antivirüs yanlış alarmı daha az.
from PyInstaller.utils.hooks import collect_all, collect_dynamic_libs, collect_submodules

datas = [("mql5/NewsExport.mq5", "mql5"), ("README_KURULUM.md", ".")]
binaries, hiddenimports = [], []
for pkg in ("MetaTrader5", "lightgbm", "reportlab", "openpyxl"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
hiddenimports += collect_submodules("sklearn")
hiddenimports += ["scipy.special._cdflib", "scipy._lib.messagestream", "sklearn.utils._typedefs", "sklearn.utils._heap",
                  "sklearn.utils._sorting", "sklearn.utils._vector_sentinel", "sklearn.neighbors._partition_nodes",
                  "server", "matplotlib.backends.backend_agg"]

a = Analysis(["main.py"], pathex=["."], binaries=binaries, datas=datas, hiddenimports=hiddenimports,
             excludes=["tkinter", "pytest", "IPython", "notebook", "optuna"], noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="XauAI", console=False, disable_windowed_traceback=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="XauAI")
