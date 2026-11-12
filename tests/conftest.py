"""Configuración común de los tests.

Añade la raíz del proyecto y `src/` a `sys.path`, igual que ocurre al ejecutar
`python src/main.py`, para que los tests importen los módulos con los mismos
nombres que usa el propio código. Fuerza además un backend de matplotlib sin
ventana, porque los tests nunca deben abrir gráficos.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
