from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any, Optional

try:
    import yaml  # optional
except Exception:
    yaml = None

import numpy as np
from .acoustics import Zs_delany_bazley, minphase_scalar_from_mag  # <<< no cycle

class MaterialLib:
    """
    - 'delany_bazley': uses sigma (Pa·s/m²) and locally reacting formula
    - 'table_mag':     magnitude table vs. bands; phase=0 or min-phase
    """
    def __init__(self, db: Dict[str, Any], use_minphase: bool = False):
        self.db = db
        self.use_minphase = bool(use_minphase)
        if "default" not in self.db:
            self.db["default"] = {"model": "delany_bazley", "sigma": 25000}

    def _interp_logfreq_mag(self, f_hz: float, bands: np.ndarray, mag: np.ndarray) -> float:
        f = max(1.0, float(f_hz))
        if bands.ndim != 1 or mag.ndim != 1 or len(bands) != len(mag) or len(bands) < 2:
            return float(mag[-1] if len(mag) else 1.0)
        b = np.asarray(bands, float)
        m = np.asarray(mag, float)
        b = np.clip(b, 1.0, None)
        x = np.log(b)
        y = np.clip(m, 0.0, 1.0)
        return float(np.interp(np.log(f), x, y, left=y[0], right=y[-1]))

    def get_R(self, name: Optional[str], f_hz: float, theta: float) -> complex:
        from .constants import Z0  # local to avoid any cross-module surprises
        key = name if (name and name in self.db) else "default"
        rec = self.db.get(key, self.db["default"])
        model = str(rec.get("model", "delany_bazley")).lower()
        ct = np.cos(max(0.0, min(float(theta), np.pi/2)))

        if model == "delany_bazley":
            sigma = float(rec.get("sigma", 25000.0))
            Zs = Zs_delany_bazley(f_hz, sigma)
            return (Zs * ct - Z0) / (Zs * ct + Z0 + 1e-12)

        elif model == "table_mag":
            bands = np.asarray(rec.get("bands", [125,250,500,1000,2000,4000,8000]), float)
            mags  = np.asarray(rec.get("mag",   [0.95,0.92,0.90,0.85,0.78,0.65,0.55]), float)
            m = float(np.clip(self._interp_logfreq_mag(f_hz, bands, mags), 0.0, 1.0))
            return minphase_scalar_from_mag(f_hz, m) if self.use_minphase else complex(m, 0.0)

        # fallback
        return complex(1.0, 0.0)

def load_materials(path: str | Path, use_minphase: bool = False) -> MaterialLib:
    p = Path(path)
    if not p.exists():
        return MaterialLib({"default": {"model": "delany_bazley", "sigma": 25000}}, use_minphase=use_minphase)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml",".yml"):
        if yaml is None:
            raise RuntimeError("PyYAML not installed; cannot read YAML materials file.")
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text) if text.strip() else {}
    if not isinstance(data, dict):
        raise RuntimeError("Materials file must contain a mapping/dict at the top level.")
    return MaterialLib(data, use_minphase=use_minphase)
