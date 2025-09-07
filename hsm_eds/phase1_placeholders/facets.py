# hsm_eds/phase1_placeholders/facets.py
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class PlaneReflector:
    n: np.ndarray     # (3,) unit normal
    p0: np.ndarray    # (3,) a point on the plane
    area: float       # total contributing area (for logging/debug)
    kind: str = "plane"

@dataclass
class TriReflector:
    v0: np.ndarray    # (3,)
    v1: np.ndarray
    v2: np.ndarray
    n: np.ndarray     # (3,) unit normal
    area: float
    kind: str = "triangle"

def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, 1e-12, None)

def extract_reflector_planes(mesh, k: int = 6, min_area: float = 0.01) -> list[PlaneReflector]:
    """
    Cluster face normals (k-means-lite) to get K dominant reflector planes.
    Plane point is area-weighted centroid of contributing faces.
    """
    faces = mesh.faces
    verts = mesh.vertices
    tri = verts[faces]                       # (F,3,3)
    e1 = tri[:,1] - tri[:,0]
    e2 = tri[:,2] - tri[:,0]
    n_raw = np.cross(e1, e2)                 # (F,3)
    area = 0.5 * np.linalg.norm(n_raw, axis=1)
    keep = area >= float(min_area)
    if not np.any(keep):
        return []
    tri = tri[keep]; n_raw = n_raw[keep]; area = area[keep]
    n = _unit(n_raw)
    cent = tri.mean(axis=1)                  # triangle centroids

    # k-means-lite: farthest-point on sphere
    W = area / (area.sum() + 1e-12)
    centers = [n[np.argmax(W)]]
    for _ in range(1, int(max(1, k))):
        # distance on sphere proxy
        d = 1 - (n @ centers[-1])**2
        idx = int(np.argmax(d * W))
        centers.append(n[idx])
    centers = np.stack(centers, axis=0)      # (k,3)

    # assign & aggregate
    dots = n @ centers.T                     # (F,k)
    lab = np.argmax(np.abs(dots), axis=1)
    planes: list[PlaneReflector] = []
    for ci in range(centers.shape[0]):
        sel = (lab == ci)
        if not np.any(sel): 
            continue
        A = float(area[sel].sum())
        if A < min_area: 
            continue
        n_mean = _unit((n[sel] * area[sel,None]).sum(axis=0)).reshape(3)
        p0_mean = (cent[sel] * area[sel,None]).sum(axis=0) / (A + 1e-12)
        planes.append(PlaneReflector(n=n_mean, p0=p0_mean, area=A))
    return planes

def extract_reflector_triangles(mesh, n_keep: int = 20, min_area: float = 0.01) -> list[TriReflector]:
    """
    Keep the N largest triangles as finite reflectors.
    """
    faces = mesh.faces
    verts = mesh.vertices
    tri = verts[faces]
    e1 = tri[:,1] - tri[:,0]
    e2 = tri[:,2] - tri[:,0]
    n_raw = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(n_raw, axis=1)
    keep = area >= float(min_area)
    if not np.any(keep):
        return []
    tri = tri[keep]; area = area[keep]; n_raw = n_raw[keep]
    order = np.argsort(-area)[:int(max(1, n_keep))]
    tri = tri[order]; area = area[order]; n = _unit(n_raw[order])
    out: list[TriReflector] = []
    for i in range(len(tri)):
        v0,v1,v2 = tri[i]
        out.append(TriReflector(v0=v0, v1=v1, v2=v2, n=n[i], area=float(area[i])))
    return out
