# hsm_eds/phase1_placeholders/los.py
from __future__ import annotations
import sys
import numpy as np

try:
    import trimesh
except Exception:
    trimesh = None

def _units_to_scale(units: str) -> float:
    return {"m": 1.0, "cm": 0.01, "mm": 0.001}.get(units, 1.0)

def load_mesh_preprocessed(obj_path: str, units: str = "m", extra_scale: float | None = None):
    """
    Load + repair + scale + recenter mesh for LOS queries.
    Returns (mesh, rmi) where rmi is a ray intersector:
      - Embree if available
      - else pure triangle intersector
      - else None
    """
    if trimesh is None:
        print("[los] trimesh not installed; LOS disabled.", file=sys.stderr)
        return None, None

    scene_or_mesh = trimesh.load(obj_path, force='mesh', process=True)
    mesh = (trimesh.util.concatenate(tuple(
        g for g in scene_or_mesh.geometry.values() if isinstance(g, trimesh.Trimesh)
    )) if isinstance(scene_or_mesh, trimesh.Scene) else scene_or_mesh)

    # Units + optional extra scaling
    s = _units_to_scale(units)
    if s != 1.0:
        mesh.apply_scale(s)
    if extra_scale not in (None, 1.0):
        mesh.apply_scale(float(extra_scale))

    # Basic repairs
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces(height=0))
    mesh.remove_unreferenced_vertices()
    mesh.merge_vertices(1e-6)
    mesh.fix_normals()

    # Recenter to bbox center (simple, deterministic)
    minb, maxb = mesh.bounds
    center = 0.5 * (minb + maxb)
    mesh.apply_translation(-center)

    # Try Embree; if it fails, fall back to triangle intersector
    rmi = None
    try:
        from trimesh.ray.ray_pyembree import RayMeshIntersector as EmbreeIntersector
        rmi = EmbreeIntersector(mesh)
        print("[los] Using Embree intersector", file=sys.stderr)
    except Exception as e:
        print(f"[los] Embree unavailable → falling back to triangle intersector ({e})", file=sys.stderr)
        try:
            from trimesh.ray.ray_triangle import RayMeshIntersector as TriIntersector
            rmi = TriIntersector(mesh)
            print("[los] Using triangle intersector", file=sys.stderr)
        except Exception as e2:
            print(f"[los] Triangle intersector unavailable ({e2}); LOS disabled.", file=sys.stderr)
            rmi = None

    return mesh, rmi

def has_line_of_sight_segment(rmi, s: np.ndarray, r: np.ndarray, tol: float = 1e-4) -> bool:
    """
    True if the open segment s→r does NOT hit the mesh before reaching r.
    Works with either Embree or triangle intersector.
    """
    if rmi is None:
        return True
    s = np.asarray(s, float); r = np.asarray(r, float)
    d = r - s
    L = float(np.linalg.norm(d))
    if L < 1e-9:
        return True
    dir1 = (d / L).reshape(1, 3)
    ori1 = s.reshape(1, 3)

    # Preferred: Embree-style API (fast)
    if hasattr(rmi, "intersects_first"):
        # Returns distance or np.inf if no hit
        dists = rmi.intersects_first(ori1, dir1)
        t = float(dists[0])
        if not np.isfinite(t):
            return True
        return not (0.0 <= t <= L - tol)

    # Fallback: generic API that gives locations
    try:
        locs, idx_ray, _ = rmi.intersects_location(ori1, dir1, multiple_hits=False)
        if len(idx_ray) == 0:
            return True
        t = float(np.linalg.norm(locs[0] - s))
        return not (0.0 <= t <= L - tol)
    except Exception:
        # Last resort: boolean "any" check if available
        if hasattr(rmi, "intersects_any"):
            any_hit = bool(rmi.intersects_any(ori1, dir1))
            if not any_hit:
                return True
            # If we don't have distances, be conservative: treat as blocked
            return False
        # If API unknown, assume clear (don’t break the run)
        return True
