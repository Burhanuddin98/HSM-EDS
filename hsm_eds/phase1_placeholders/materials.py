# placeholder: material parsing + R(f,θ) per facet will go here in Phase 1
# hsm_eds/materials.py
from __future__ import annotations
import json, math
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np

from .constants import Z0
from .reflections import (
    Zs_delany_bazley,
    reflection_coeff_locally_reacting,
    R_mag_vs_freq,                # fallback curve (if a material missing)
    minphase_scalar_from_mag
)

class MaterialLib:
    def __init__(self, table: Dict[str, Any], use_minphase: bool = False):
        self.table = table or {}
        self.use_minphase = bool(use_minphase)

    def has(self, name: str) -> bool:
        return name in self.table

    def _R_table_mag(self, f: float, theta: np.ndarray | float, spec: Dict[str, Any]) -> complex | np.ndarray:
        bands = np.asarray(spec.get("bands", []), float)
        mags  = np.asarray(spec.get("mag",   []), float)
        if bands.size >= 2 and mags.size == bands.size:
            m = float(np.interp(float(f), bands, mags, left=mags[0], right=mags[-1]))
        else:
            # fallback to generic curve
            m = float(R_mag_vs_freq(f))
        if self.use_minphase:
            return minphase_scalar_from_mag(float(f), m)
        else:
            return complex(m, 0.0)

    def get_R(self, name: Optional[str], f: float, theta: np.ndarray | float, sigma_default: float = 25000.0):
        """
        Returns complex reflection coefficient R(f,theta) for the given material name.
        If name missing or unknown: Delany–Bazley with sigma_default.
        """
        spec = self.table.get(name or "default") or self.table.get("default")
        if spec is None:
            # default porous
            Zs = Zs_delany_bazley(f, sigma_default)
            return reflection_coeff_locally_reacting(f, theta, Zs)

        model = (spec.get("model") or "delany_bazley").lower()
        if model == "delany_bazley":
            sigma = float(spec.get("sigma", sigma_default))
            Zs = Zs_delany_bazley(f, sigma)
            return reflection_coeff_locally_reacting(f, theta, Zs)
        elif model in ("table_mag", "table"):
            return self._R_table_mag(f, theta, spec)
        else:
            # unknown model → fallback
            Zs = Zs_delany_bazley(f, sigma_default)
            return reflection_coeff_locally_reacting(f, theta, Zs)

def load_materials(path: Optional[str], use_minphase: bool = False) -> MaterialLib:
    if not path:
        return MaterialLib({"default": {"model":"delany_bazley","sigma":25000}}, use_minphase)
    p = Path(path)
    if not p.exists():
        print(f"[materials] file not found: {p} — using default", flush=True)
        return MaterialLib({"default": {"model":"delany_bazley","sigma":25000}}, use_minphase)
    text = p.read_text(encoding="utf-8")
    try:
        # allow json or very simple yaml (key: value, no nesting tricks)
        if p.suffix.lower() in (".yaml", ".yml"):
            import re
            data: Dict[str, Any] = {}
            block = None
            for line in text.splitlines():
                if not line.strip() or line.strip().startswith("#"): continue
                if re.match(r"^\S+:\s*$", line):
                    block = line.split(":")[0].strip()
                    data[block] = {}
                else:
                    m = re.match(r"^\s+(\S+):\s*(.+)$", line)
                    if m and block:
                        k, v = m.group(1), m.group(2)
                        try:
                            data[block][k] = json.loads(v)
                        except Exception:
                            data[block][k] = v
            return MaterialLib(data, use_minphase)
        else:
            return MaterialLib(json.loads(text), use_minphase)
    except Exception as e:
        print(f"[materials] parse failed ({e}) — using default", flush=True)
        return MaterialLib({"default": {"model":"delany_bazley","sigma":25000}}, use_minphase)
