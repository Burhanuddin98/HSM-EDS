from __future__ import annotations
import numpy as np

def _vtk_flatten_xyz_to_vtk(v_xyz: np.ndarray) -> np.ndarray:
    return np.asarray(v_xyz, np.float32).transpose(2,1,0).ravel()

def write_vti_scalar(path: str, x, y, z, name_to_array):
    Nx, Ny, Nz = len(x), len(y), len(z)
    dx = float(x[1]-x[0]) if Nx>1 else 1.0
    dy = float(y[1]-y[0]) if Ny>1 else 1.0
    dz = float(z[1]-z[0]) if Nz>1 else 1.0
    origin = (float(x[0]), float(y[0]), float(z[0]))
    spacing = (dx, dy, dz)
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">\n')
        f.write(f'  <ImageData WholeExtent="0 {Nx-1} 0 {Ny-1} 0 {Nz-1}" Origin="{origin[0]} {origin[1]} {origin[2]}" Spacing="{spacing[0]} {spacing[1]} {spacing[2]}">\n')
        f.write(f'    <Piece Extent="0 {Nx-1} 0 {Ny-1} 0 {Nz-1}">\n')
        f.write('      <PointData Scalars="scalars">\n')
        for name, vol in name_to_array.items():
            flat = _vtk_flatten_xyz_to_vtk(vol)
            f.write(f'        <DataArray type="Float32" Name="{name}" format="ascii">\n')
            for i in range(0, flat.size, 12_000):
                chunk = flat[i:i+12_000]
                f.write(" " + " ".join(f"{v:.6e}" for v in chunk) + "\n")
            f.write('        </DataArray>\n')
        f.write('      </PointData>\n')
        f.write('      <CellData/>\n')
        f.write('    </Piece>\n')
        f.write('  </ImageData>\n')
        f.write('</VTKFile>\n')

def write_pvd(path: str, freq_list, stem: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n  <Collection>\n')
        for fHz in freq_list:
            tag = int(round(fHz))
            f.write(f'    <DataSet timestep="{tag}" file="{stem}_f{tag:04d}.vti"/>\n')
        f.write('  </Collection>\n</VTKFile>\n')
