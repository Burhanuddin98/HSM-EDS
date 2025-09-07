# hsm_eds/io_zarr.py
from __future__ import annotations
import sys
import numpy as np

try:
    import zarr
except Exception:
    zarr = None

def _req_group(root, name: str):
    # robust for both zarr v2 and v3
    if name in root:
        return root[name]
    try:
        return root.create_group(name)
    except TypeError:
        # v2 compat
        return root.require_group(name)

def _create_or_overwrite_array(g, name: str, shape, dtype, chunks, data):
    # delete if exists
    try:
        if name in g:
            del g[name]
    except Exception:
        pass
    # always provide shape, dtype, chunks, data (v2 and v3 accept this)
    return g.create_dataset(name, shape=shape, dtype=dtype, chunks=chunks, data=data)

def write_zarr_complex(path: str,
                       x: np.ndarray, y: np.ndarray, z: np.ndarray,
                       f_list, P_complex: np.ndarray,
                       chunks=(32,32,32,1)) -> None:
    if zarr is None:
        print("[warn] zarr not installed; skipping Zarr export.", file=sys.stderr)
        return

    # open group (works for v2/v3)
    root = zarr.open_group(path, mode="w")

    # coords
    gcoords = _req_group(root, "coords")
    x32 = np.asarray(x, dtype=np.float32)
    y32 = np.asarray(y, dtype=np.float32)
    z32 = np.asarray(z, dtype=np.float32)
    f32 = np.asarray(list(f_list), dtype=np.float32)

    _create_or_overwrite_array(gcoords, "x",
                               shape=x32.shape, dtype="float32",
                               chunks=(min(2048, x32.size),), data=x32)
    _create_or_overwrite_array(gcoords, "y",
                               shape=y32.shape, dtype="float32",
                               chunks=(min(2048, y32.size),), data=y32)
    _create_or_overwrite_array(gcoords, "z",
                               shape=z32.shape, dtype="float32",
                               chunks=(min(2048, z32.size),), data=z32)
    _create_or_overwrite_array(gcoords, "f",
                               shape=f32.shape, dtype="float32",
                               chunks=(min(256, f32.size),), data=f32)

    # vars (Nx,Ny,Nz,Nf)
    Nx, Ny, Nz, Nf = P_complex.shape
    greal = _req_group(root, "vars")

    _create_or_overwrite_array(greal, "P_real",
                               shape=(Nx,Ny,Nz,Nf), dtype="float32",
                               chunks=(min(chunks[0], Nx),
                                       min(chunks[1], Ny),
                                       min(chunks[2], Nz),
                                       min(chunks[3], Nf)),
                               data=P_complex.real.astype(np.float32))

    _create_or_overwrite_array(greal, "P_imag",
                               shape=(Nx,Ny,Nz,Nf), dtype="float32",
                               chunks=(min(chunks[0], Nx),
                                       min(chunks[1], Ny),
                                       min(chunks[2], Nz),
                                       min(chunks[3], Nf)),
                               data=P_complex.imag.astype(np.float32))
