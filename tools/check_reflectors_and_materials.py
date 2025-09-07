from __future__ import annotations
import json, sys, math, argparse
from pathlib import Path
import numpy as np

# --- ensure project root is on sys.path ---
THIS = Path(__file__).resolve()
ROOT = THIS.parents[1]  # ...\HSM-EDS\HSM-EDS
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hsm_eds.materials import load_materials

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reflectors", type=str, default=str(ROOT / "reflectors.json"))
    ap.add_argument("--materials",  type=str, default=str(ROOT / "materials.json"))
    ap.add_argument("--assign", type=str, default=None,
        help="e.g. 'nx=glass,ny=concrete,nz=glass' or 'plane:0=glass,tri:all=carpet'")
    ap.add_argument("--write", action="store_true", help="Write patched reflectors.json if --assign used.")
    ap.add_argument("--minphase", action="store_true", help="Use min-phase for table_mag magnitudes.")
    args = ap.parse_args()

    rpath = Path(args.reflectors)
    if not rpath.exists():
        print(f"[x] reflectors file not found: {rpath}")
        sys.exit(1)
    refl = json.loads(rpath.read_text(encoding="utf-8"))

    mats = load_materials(args.materials, use_minphase=args.minphase)

    n_planes = sum(1 for r in refl if r.get("kind") == "plane")
    n_tris   = sum(1 for r in refl if r.get("kind","").startswith("tri"))
    print(f"[ok] reflectors: planes={n_planes}, triangles={n_tris}")

    for i, r in enumerate(refl[:min(5, len(refl))]):
        if r.get("kind") == "plane":
            print(f"  plane[{i}]: n={r.get('n')}, p0={r.get('p0')}, area≈{r.get('area')}, material={r.get('material','(default)')}")
        else:
            print(f"  tri[{i}]: area≈{r.get('area')}, material={r.get('material','(default)')}")

    # Show sample |R|
    freqs = [500, 1000, 2000, 4000]
    thetas = [0.0, math.radians(30), math.radians(60)]
    names = set(x.get("material", "default") for x in refl) | {"default"}
    print("\n[materials] sample |R| by material:")
    for name in sorted(names):
        row = []
        for f in freqs:
            row.append([abs(complex(mats.get_R(name, f, th))) for th in thetas])
        print(f"  {name}: " + " | ".join(
            f"f={f:4d}Hz -> [{vals[0]:.3f},{vals[1]:.3f},{vals[2]:.3f}]" for f, vals in zip(freqs, row)
        ))

    # Optional assignment
    if args.assign:
        spec = args.assign
        changed = 0
        if "nx=" in spec or "ny=" in spec or "nz=" in spec:
            axis_map = dict(tok.split("=",1) for tok in spec.split(",") if "=" in tok)
            axis_map = {k.strip(): v.strip() for k,v in axis_map.items()}
            for r in refl:
                if r.get("kind") == "plane":
                    n = np.array(r["n"], float)
                    a = int(np.argmax(np.abs(n)))
                    key = ("nx","ny","nz")[a]
                    mat = axis_map.get(key)
                    if mat:
                        r["material"] = mat
                        changed += 1
        else:
            for token in spec.split(","):
                if "=" not in token: continue
                lhs, mat = token.split("=",1)
                kind, idx = [x.strip() for x in lhs.split(":",1)]
                mat = mat.strip()
                if idx == "all":
                    for r in refl:
                        if r.get("kind","").startswith(kind):
                            r["material"] = mat
                            changed += 1
                else:
                    target = int(idx)
                    c = -1
                    for r in refl:
                        if r.get("kind","").startswith(kind):
                            c += 1
                            if c == target:
                                r["material"] = mat
                                changed += 1
                                break
        print(f"\n[assign] tagged {changed} reflectors")
        if args.write and changed > 0:
            rpath.write_text(json.dumps(refl, indent=2), encoding="utf-8")
            print(f"[write] updated {rpath}")

if __name__ == "__main__":
    main()
