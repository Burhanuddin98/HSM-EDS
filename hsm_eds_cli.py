#!/usr/bin/env python
from __future__ import annotations
import argparse, sys, re, json
from pathlib import Path
import numpy as np
from scipy.io import wavfile

# --- package imports (assumes you're running from project root) ---
try:
    from hsm_eds.constants import C0
    from hsm_eds.edges import edges_from_obj, build_default_scene_edges
    from hsm_eds.grid import compute_tile_P  # grid tile solver (S,Rx,Ry,D + mesh reflect)
    from hsm_eds.io_vti import write_vti_scalar, write_pvd
    try:
        from hsm_eds.io_zarr import write_zarr_complex  # optional
    except Exception:
        write_zarr_complex = None

    from hsm_eds.spectrum_ir import run_ir  # IR solver (now returns 6 components)
    # LOS + reflector extraction
    from hsm_eds.phase1_placeholders.los import load_mesh_preprocessed
    from hsm_eds.phase1_placeholders.facets import (
        extract_reflector_planes, extract_reflector_triangles
    )
    # Materials database (optional)
    try:
        from hsm_eds.materials import load_materials
    except Exception:
        load_materials = None

except Exception as e:
    print("[cli] import error: make sure you’re running from the project root or that the package is on PYTHONPATH.", file=sys.stderr)
    raise


# --------------------------- small helpers ---------------------------
def parse_bbox(s: str | None):
    if not s:
        return (-2.0, 2.0, -2.0, 2.0, -2.0, 2.0)
    m = dict((k, float(v)) for k, v in re.findall(r'(\w+)\s*=\s*([-+eE0-9\.]+)', s))
    try:
        return (m["xmin"], m["xmax"], m["ymin"], m["ymax"], m["zmin"], m["zmax"])
    except KeyError:
        raise ValueError("bbox must include xmin,xmax,ymin,ymax,zmin,zmax")


def build_axes_from_bbox(bbox, f_hz: float, lambda6: bool,
                         nx: int | None, ny: int | None, nz: int | None):
    xmin, xmax, ymin, ymax, zmin, zmax = bbox
    Lx = max(1e-9, xmax - xmin); Ly = max(1e-9, ymax - ymin); Lz = max(1e-9, zmax - zmin)
    if lambda6 and (nx is None or ny is None or nz is None):
        lam = C0 / max(1.0, f_hz)
        d = lam / 6.0
        nx = nx or max(2, int(round(Lx / d)) + 1)
        ny = ny or max(2, int(round(Ly / d)) + 1)
        nz = nz or max(2, int(round(Lz / d)) + 1)
    else:
        nx = nx or 81
        ny = ny or 81
        nz = nz or 81
    x = np.linspace(xmin, xmax, int(nx))
    y = np.linspace(ymin, ymax, int(ny))
    z = np.linspace(zmin, zmax, int(nz))
    return x, y, z


def parse_vec3(s: str, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    try:
        arr = np.fromstring(s, sep=",", dtype=float)
        if arr.size != 3:
            raise ValueError
        return arr
    except Exception:
        return np.array(default, dtype=float)


# --------------------------- main ---------------------------
def main():
    ap = argparse.ArgumentParser(description="HSM-EDS CLI: IR (S,Rx,Ry,Rm,D,total), 3D grids (VTI/PVD/Zarr), mesh LOS & reflectors.")

    # Geometry & edges
    ap.add_argument("--obj", type=str, default=None, help="OBJ/STL path to extract sharp edges & build LOS BVH.")
    ap.add_argument("--units", type=str, default="m", choices=["m","cm","mm"], help="Geometry units (default m).")
    ap.add_argument("--scale", type=float, default=None, help="Additional scale factor after units.")

    ap.add_argument("--edges", type=int, default=1, help="Max number of OBJ edges to use.")
    ap.add_argument("--thresh", type=float, default=70.0, help="Dihedral angle threshold (deg) for sharp edge.")
    ap.add_argument("--minlen", type=float, default=0.20, help="Minimum edge length (m) (auto-relaxed to 2% bbox).")
    ap.add_argument("--aabb", action="store_true", help="Fallback to AABB edges if no sharp edges found.")
    ap.add_argument("--edge-debug", action="store_true", help="Print edge extraction details.")

    # LOS / Reflectors
    ap.add_argument("--obj-los", action="store_true", help="Use mesh-based LOS (ray casting). Enabled automatically if --reflect-mesh.")
    ap.add_argument("--reflect-mesh", action="store_true", help="Enable first-order reflections from mesh facets/planes.")
    ap.add_argument("--reflectors", type=str, default="planes", choices=["planes","triangles"], help="Reflector extraction mode.")
    ap.add_argument("--reflectors-k", type=int, default=6, help="Number of dominant planes when --reflectors=planes.")
    ap.add_argument("--reflectors-n", type=int, default=20, help="Number of largest triangles when --reflectors=triangles.")
    ap.add_argument("--reflect-min-area", type=float, default=0.01, help="Min facet area (m^2) for reflector selection.")
    ap.add_argument("--materials", type=str, default=None, help="Path to materials.json (absorption/impedance models).")

    # IR / physics
    ap.add_argument("--planes", type=str, default="both", choices=["both","x","y","none"], help="Include canonical x/y planes.")
    ap.add_argument("--fs", type=int, default=48000, help="Sample rate.")
    ap.add_argument("--T", type=float, default=0.25, help="IR length (s).")
    ap.add_argument("--fmax", type=float, default=8000.0, help="Max physics frequency (Hz).")
    ap.add_argument("--Nsamp", type=int, default=401, help="Samples per edge for diffraction (>=21).")
    ap.add_argument("--shadow", action="store_true", help="Shadow direct ray using canonical wedge LOS.")
    ap.add_argument("--solo", type=str, default=None, choices=["S","Rx","Ry","Rm","D","total"], help="Render only this component.")
    ap.add_argument("--mute", type=str, default="", help="Comma-separated components to remove (e.g., 'S,Rx').")
    ap.add_argument("--sigma", type=float, default=25000.0, help="Porous flow resistivity σ for Zs(f).")
    ap.add_argument("--no-air", action="store_true", help="Disable air absorption.")
    ap.add_argument("--Rmag-minphase", action="store_true", help="Use min-phase(|R(f)|) for canonical planes.")
    ap.add_argument("--taper", type=float, default=0.05, help="High-f one-sided cosine taper fraction.")
    ap.add_argument("--no-components-wav", action="store_true", help="Do not write per-component WAVs.")

    # Source/Receiver for IR
    ap.add_argument("--s", type=str, default="0,0,0", help="Source coordinates x,y,z (m). Default 0,0,0")
    ap.add_argument("--r", type=str, default="1,0,1", help="Receiver coordinates x,y,z (m). Default 1,0,1")

    # 3D grid / export
    ap.add_argument("--grid3d", action="store_true", help="Compute a 3D complex pressure field and export (VTI/PVD/Zarr).")
    ap.add_argument("--bbox", type=str, default=None, help='World box: "xmin=...,xmax=...,ymin=...,ymax=...,zmin=...,zmax=...".')
    ap.add_argument("--grid-freq", type=float, default=None, help="Single frequency (Hz) for 3D grid.")
    ap.add_argument("--grid-freqs", type=str, default=None, help="Comma-separated frequencies (Hz), e.g. '500,1000,2000'.")
    ap.add_argument("--lambda6", action="store_true", help="Use Δ = c/(6f) spacing for the grid.")
    ap.add_argument("--nx", type=int, default=None, help="Grid samples in X (overrides lambda/6).")
    ap.add_argument("--ny", type=int, default=None, help="Grid samples in Y (overrides lambda/6).")
    ap.add_argument("--nz", type=int, default=None, help="Grid samples in Z (overrides lambda/6).")
    ap.add_argument("--tile", type=int, default=32, help="Tile edge (voxels) for bricked evaluation.")
    ap.add_argument("--grid-noD", action="store_true", help="Skip diffraction term in 3D field.")
    ap.add_argument("--p0", type=float, default=20e-6, help="SPL reference pressure (Pa). <=0 → dB rel. max.")
    ap.add_argument("--outstem", type=str, default="fields", help="Output stem for VTI/Zarr/PVD.")
    ap.add_argument("--zarr", type=str, default=None, help="Optional Zarr path, e.g. .\\volume.zarr (stores complex P).")

    args = ap.parse_args()
    print("[cli] starting…")

    # guards
    if args.fmax > args.fs/2:
        args.fmax = args.fs/2
    if args.Nsamp < 21:
        args.Nsamp = 21

    # Parse source/receiver for IR
    s = parse_vec3(args.s, default=(0,0,0))
    r = parse_vec3(args.r, default=(1,0,1))

    # ---------------- load edges ----------------
    if args.obj:
        edges = edges_from_obj(
            args.obj,
            max_edges=max(1, args.edges),
            dihedral_thresh_deg=args.thresh,
            min_len=args.minlen,
            use_aabb_if_empty=args.aabb,
            debug=args.edge_debug,
            units=args.units,
            extra_scale=args.scale
        )
    else:
        edges = build_default_scene_edges()
    print(f"[cli] edges: {len(edges)}")

    # ---------------- LOS intersector (if needed) + reflectors ----------------
    rmi = None
    mesh_los = None
    if args.obj and (args.obj_los or args.reflect_mesh):
        try:
            mesh_los, rmi = load_mesh_preprocessed(args.obj, units=args.units, extra_scale=args.scale)
            print("[los] Using Embree intersector")
        except Exception as e:
            print(f"[los] Embree unavailable → falling back to triangle intersector ({e})", file=sys.stderr)
            mesh_los, rmi = load_mesh_preprocessed(args.obj, units=args.units, extra_scale=args.scale, prefer_embree=False)
            print("[los] Using triangle intersector")

    reflectors = None
    if args.reflect_mesh and mesh_los is not None:
        if args.reflectors == "planes":
            reflectors = extract_reflector_planes(mesh_los, k=args.reflectors_k, min_area=args.reflect_min_area)
        else:
            reflectors = extract_reflector_triangles(mesh_los, n_keep=args.reflectors_n, min_area=args.reflect_min_area)
        print(f"[reflect] built {len(reflectors)} reflectors")

    # Materials (optional)
    materials = None
    if args.materials:
        if load_materials is None:
            print("[materials] support not available (module missing)", file=sys.stderr)
        else:
            materials = load_materials(args.materials)
            # ensure every reflector has a material tag
            if reflectors is not None:
                for rf in reflectors:
                    if getattr(rf, "material", None) is None:
                        rf.material = "default"

    # ---------------- GRID 3D ----------------
    do_grid = bool(args.grid3d or args.grid_freq or args.grid_freqs)
    if do_grid:
        bbox = parse_bbox(args.bbox)
        if args.grid_freqs:
            f_list = [float(tok) for tok in args.grid_freqs.split(",") if tok.strip()]
        else:
            f_list = [float(args.grid_freq or 1000.0)]
        x, y, z = build_axes_from_bbox(bbox, f_list[0], args.lambda6, args.nx, args.ny, args.nz)
        Nx, Ny, Nz = len(x), len(y), len(z)
        tile = max(8, int(args.tile))
        print(f"[grid] freqs={f_list} :: {Nx}×{Ny}×{Nz} voxels, tile {tile}")

        # allocate for optional Zarr
        P_accum = None
        if args.zarr:
            P_accum = np.zeros((Nx, Ny, Nz, len(f_list)), dtype=np.complex128)

        for fi, f_hz in enumerate(f_list):
            # sweep slabs along z
            Pvol = np.zeros((Nx, Ny, Nz), dtype=np.complex128)
            for z0 in range(0, Nz, tile):
                z1 = min(Nz, z0 + tile)
                Zslice = z[z0:z1]
                X2, Y2, Z2 = np.meshgrid(x, y, Zslice, indexing="ij")  # (Nx,Ny,tz)
                R_tile = np.stack([X2, Y2, Z2], axis=-1)               # (Nx,Ny,tz,3)

                Pslab = compute_tile_P(
                    R_tile, s=s, freq=f_hz,
                    planes_enabled={"both":("x","y"),"x":("x",),"y":("y",),"none":tuple()}[args.planes],
                    use_air=(not args.no_air),
                    use_minphase_Rmag=args.Rmag_minphase,
                    sigma=args.sigma,
                    edges=edges,
                    include_D=(not args.grid_noD),
                    Nsamp_edge=args.Nsamp,
                    reflectors=reflectors,
                    rmi=rmi,
                    materials=materials
                )
                Pvol[:, :, z0:z1] = Pslab

            # Export VTI
            absP = np.abs(Pvol); absP = np.where(np.isfinite(absP), absP, 0.0)
            if args.p0 and args.p0 > 0:
                Lp = 20*np.log10(absP / args.p0 + 1e-12).astype(np.float32)
            else:
                amax = float(np.max(absP)) if np.isfinite(np.max(absP)) and np.max(absP)>0 else 1.0
                Lp = 20*np.log10(absP / amax + 1e-12).astype(np.float32)
            phase = np.angle(Pvol).astype(np.float32)

            tag = int(round(f_hz))
            vti_path = f"{args.outstem}_f{tag:04d}.vti"
            write_vti_scalar(vti_path, x, y, z, {"Lp": Lp, "phase": phase})
            print(f"[grid] wrote {vti_path}")

            if P_accum is not None:
                P_accum[..., fi] = Pvol

        if len(f_list) > 1:
            pvd_path = f"{args.outstem}.pvd"
            write_pvd(pvd_path, f_list, args.outstem)
            print(f"[grid] wrote {pvd_path}")

        if args.zarr and write_zarr_complex is not None:
            write_zarr_complex(args.zarr, x, y, z, f_list, P_accum,
                               chunks=(min(32, Nx), min(32, Ny), min(32, Nz), 1))
            print(f"[grid] wrote Zarr {args.zarr}")

    # ---------------- IR (single s,r) ----------------
    planes_enabled = {"both":("x","y"),"x":("x",),"y":("y",),"none":tuple()}[args.planes]
    mute_set = set([p.strip() for p in args.mute.split(",") if p.strip()])

    (h_S, h_Rx, h_Ry, h_Rm, h_D, h_total), f_bins, Hs, LOS_blocked = run_ir(
        s, r, edges,
        planes_enabled=planes_enabled,
        shadow_direct=args.shadow,
        fs=args.fs, T_ir=args.T, fmax_phys=args.fmax,
        Nsamples_edge=args.Nsamp,
        solo=args.solo,
        mute=mute_set,
        porous_sigma=args.sigma,
        use_air_abs=(not args.no_air),
        use_minphase_Rmag=args.Rmag_minphase,
        taper_frac=args.taper,
        reflectors=reflectors,
        rmi=rmi,
        materials=materials
    )

    # Write WAVs
    if not args.no_components_wav:
        wavfile.write("ir_S.wav",  args.fs, h_S.astype(np.float32))
        wavfile.write("ir_Rx.wav", args.fs, h_Rx.astype(np.float32))
        wavfile.write("ir_Ry.wav", args.fs, h_Ry.astype(np.float32))
        wavfile.write("ir_Rm.wav", args.fs, h_Rm.astype(np.float32))  # mesh reflections
        wavfile.write("ir_D.wav",  args.fs, h_D.astype(np.float32))
    wavfile.write("ir_total.wav", args.fs, h_total.astype(np.float32))
    print("Wrote ir_total.wav", "(and component WAVs)" if not args.no_components_wav else "")


if __name__ == "__main__":
    main()
