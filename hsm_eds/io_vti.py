from __future__ import annotations
import numpy as np

def write_vti_scalar(path, x, y, z, name_to_array: dict[str, np.ndarray]):
    """
    Write VTK ImageData (.vti) file with multiple scalar volumes.
    x, y, z: 1D coordinate arrays
    name_to_array: dict of {name: 3D array (Nx,Ny,Nz)} in (x,y,z) order
    """
    Nx, Ny, Nz = len(x), len(y), len(z)
    dx = (x[1]-x[0]) if Nx>1 else 1.0
    dy = (y[1]-y[0]) if Ny>1 else 1.0
    dz = (z[1]-z[0]) if Nz>1 else 1.0
    origin = (float(x[0]), float(y[0]), float(z[0]))
    spacing = (float(dx), float(dy), float(dz))

    def flat_f(v):
        # reorder (Nx,Ny,Nz) → (z,y,x) for VTK
        return np.asarray(v, dtype=np.float32).transpose(2,1,0).ravel()

    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">\n')
        f.write(f'  <ImageData WholeExtent="0 {Nx-1} 0 {Ny-1} 0 {Nz-1}" Origin="{origin[0]} {origin[1]} {origin[2]}" Spacing="{spacing[0]} {spacing[1]} {spacing[2]}">\n')
        f.write(f'    <Piece Extent="0 {Nx-1} 0 {Ny-1} 0 {Nz-1}">\n')
        f.write('      <PointData Scalars="scalars">\n')
        for name, arr in name_to_array.items():
            data = flat_f(arr)
            f.write(f'        <DataArray type="Float32" Name="{name}" format="ascii">\n')
            for i in range(0, data.size, 9_000):
                chunk = data[i:i+9_000]
                f.write(" " + " ".join(f"{v:.6e}" for v in chunk) + "\n")
            f.write('        </DataArray>\n')
        f.write('      </PointData>\n')
        f.write('      <CellData/>\n')
        f.write('    </Piece>\n')
        f.write('  </ImageData>\n')
        f.write('</VTKFile>\n')


def write_pvd(path, freqs: list[float], stem: str):
    """
    Write ParaView .pvd collection file for a sweep of frequencies.
    Each frequency expects a VTI file named {stem}_f####.vti
    """
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n')
        f.write('  <Collection>\n')
        for f_hz in freqs:
            tag = int(round(f_hz))
            fname = f"{stem}_f{tag:04d}.vti"
            f.write(f'    <DataSet timestep="{tag}" file="{fname}"/>\n')
        f.write('  </Collection>\n')
        f.write('</VTKFile>\n')
