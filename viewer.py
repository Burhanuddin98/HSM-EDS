# viewer.py
import streamlit as st
import zarr, numpy as np, matplotlib.pyplot as plt

z = zarr.open("volume.zarr", mode="r")
x, y, zc, f = z["coords/x"][:], z["coords/y"][:], z["coords/z"][:], z["coords/f"][:]
P = z["vars/P_real"][:] + 1j*z["vars/P_imag"][:]

fi = st.slider("Frequency index", 0, len(f)-1, 0)
zi = st.slider("Z slice index", 0, len(zc)-1, len(zc)//2)

slice2d = 20*np.log10(np.abs(P[:,:,zi,fi]) / np.max(np.abs(P[:,:,:,fi])) + 1e-12)

fig, ax = plt.subplots()
im = ax.imshow(slice2d.T, extent=[x.min(), x.max(), y.min(), y.max()],
               origin="lower", cmap="inferno", vmin=-40, vmax=0)
fig.colorbar(im, ax=ax, label="dB rel. max")
ax.set_title(f"z={zc[zi]:.2f} m, f={f[fi]:.0f} Hz")
st.pyplot(fig)
