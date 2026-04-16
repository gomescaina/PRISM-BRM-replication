#!/usr/bin/env python3
"""
Compatibilidade: este script delega para o relatório unificado.

Saída única: docs/s2_calibration/RELATORIO_CALIBRAÇÃO_S2_FULL_METRICS.html
(mesmas flags que o script principal).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parent / "generate_s2_full_calibration_report.py"


def main() -> None:
    cmd = [sys.executable, str(_SCRIPT), *sys.argv[1:]]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
