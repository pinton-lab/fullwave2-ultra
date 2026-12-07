# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Gianmarco Pinton
"""GPU gate: the plane hand-off (fullwave2_ultra.handoff).

A focused beam is written analytically on a plane as a hand-off file and
injected into 3D decks at 6 points per wavelength. Three checks, each against
a number:

  A. INJECTION. Homogeneous lossless water, linear. The field on the x-z slice
     is compared at every depth with the exact angular-spectrum propagation of
     the same plane, P(kx, ky, f) exp(-i kz d). Relative L2 error <= 5 %.
  B. TRANSPARENCY. The same deck with a reflecting slab (2900 m/s, 1850 kg/m^3,
     0.7 mm) downstream. Between the sheet and the slab the difference
     (slab - water) holds only the reflected wave, travelling toward -z; any
     +z part would be a re-reflection by the source sheet. <= -35 dB.
  C. ATTENUATION. A uniform power-law medium (1 dB/cm/MHz^1.2) against the
     lossless run: the fundamental's fluence on the axis must fall between two
     depths by exp(-2 alpha(f0) dz). Within 5 %.

Invoked by tests/test_handoff.sh; run directly as:
    python tests/check_handoff.py <bin_dir> [workdir]
"""
import os
import sys
import tempfile
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fullwave2_ultra import handoff as H  # noqa: E402

C, RHO, F0 = 1500.0, 1000.0, 1.0e6
D_FOCUS, W_AP = 12e-3, 4e-3           # focal distance, 1/e amplitude radius
Z_END = 16e-3
A0, YPOW = 1.0, 1.2                   # dB/cm/MHz^y


def synthetic_handoff(path, amp=1.0e5):
    dX, n = 0.3e-3, 68
    x = (np.arange(n) - n // 2) * dX
    dT = 1 / (F0 * 32)
    nT = 512
    tau = (np.arange(nT) - nT // 2) * dT
    r2 = x[:, None] ** 2 + x[None, :] ** 2
    delay = (np.sqrt(D_FOCUS ** 2 + r2) - D_FOCUS) / C         # outer rings fire earlier
    t = tau[None, None, :] + delay[:, :, None]
    w = 6 / F0
    burst = np.where(np.abs(t) < w / 2, np.cos(np.pi * t / w) ** 2 * np.sin(2 * np.pi * F0 * t), 0.0)
    p = amp * np.exp(-r2 / W_AP ** 2)[:, :, None] * burst
    np.savez_compressed(path, p=p.astype(np.float32), x=x, y=x, tau=tau, dX=dX, dY=dX, dT=dT,
                        z_plane=0.0, f0=F0, c=C, rho=RHO, beta=0.0, alpha0=0.0, y_pow=1.0,
                        direction="+z", convention="p(x,y,tau), tau = t - z_plane/c, axis at index n//2")


def reference_slice(h, g, z, coords, tau):
    """Exact linear propagation of the hand-off to the x-z slice (y = 0)."""
    nX, nY, nT = h.p.shape
    nt_pad = int(np.ceil((tau[-1] - h.tau[0] + (z.max() - h.z_plane) / h.c) / h.dT)) + nT
    nt_pad += nt_pad % 2
    w = H._tukey(nX, 0.05)[:, None, None] * H._tukey(nY, 0.05)[None, :, None]
    Pt = np.fft.rfft(h.p.astype(np.float64) * w, n=nt_pad, axis=2)
    f = np.fft.rfftfreq(nt_pad, h.dT)
    kx = 2 * np.pi * np.fft.fftfreq(nX, h.dX)
    ky = 2 * np.pi * np.fft.fftfreq(nY, h.dY)
    k2 = kx[:, None] ** 2 + ky[None, :] ** 2
    E = np.exp(1j * np.outer(coords - h.x[0], kx)) / nX
    e0 = np.exp(1j * ky * (0 - h.y[0])) / nY
    out = np.zeros((tau.size, z.size, coords.size))
    tt = tau - h.tau[0]
    for b in np.flatnonzero((f > 0) & (f < g.f_stop)):
        fb = f[b]
        wb = 1.0 if fb <= g.f_max else 0.5 * (1 + np.cos(np.pi * (fb - g.f_max) / (g.f_stop - g.f_max)))
        A = np.fft.fft2(Pt[:, :, b]) * wb
        k = 2 * np.pi * fb / h.c
        kz = np.sqrt(np.clip(k ** 2 - k2, 0, None))
        prop = k2 < k ** 2
        spec = np.stack([E @ (np.where(prop, A * np.exp(-1j * kz * (zz - h.z_plane)), 0) @ e0) for zz in z])
        out += np.real(np.multiply.outer(np.exp(2j * np.pi * fb * tt), spec)) * 2 / nt_pad
    return out


def band_fluence(p, dt, lo, hi):
    F = np.fft.rfft(p.astype(np.float64), axis=0) * dt
    f = np.fft.rfftfreq(p.shape[0], dt)
    b = (f > lo) & (f < hi)
    return 2 * (np.abs(F[b]) ** 2).sum(0) / (p.shape[0] * dt)


def main(bin_dir, work):
    hp = os.path.join(work, "handoff.npz")
    synthetic_handoff(hp)
    h = H.load_handoff(hp)
    water = dict(c=C, rho=RHO, beta=0.0, alpha0=0.0, y=1.0)
    zs = 7e-3
    media = dict(
        water=H.layered_medium(water),
        slab=H.layered_medium(water, [(zs, dict(c=2900.0, rho=1850.0)), (zs + 0.7e-3, dict(c=C, rho=RHO))]),
        lossy=H.layered_medium(dict(water, alpha0=A0, y=YPOW)))
    kw = dict(ppw=6.0, n_harm=1, z_end=Z_END, record=("xz",), c_max=2900.0)   # one dT for all three
    for name, med in media.items():
        d = os.path.join(work, name)
        hh = h if name != "lossy" else H.Handoff(**{**h.__dict__, "alpha0": A0, "y_pow": YPOW})
        H.build_stage2(hh, d, medium=med, **kw)
        H.run_deck(d, bin_dir=bin_dir)
    meta, rec, tau = H.read_records(os.path.join(work, "water"))
    g = H.Stage2Grid(**meta["grid"])
    z, x = g.z(), g.xs()
    dt = meta["modT"] * g.dT
    ok = True

    # A
    iz = np.arange(g.i_sheet + 2, g.nz, 3)
    fw = rec["xz"][:, iz, :]
    ref = reference_slice(h, g, z[iz], x, tau)
    err = np.sqrt(((fw - ref) ** 2).sum((0, 2)) / (ref ** 2).sum((0, 2)))
    k = int(np.argmax(np.abs(ref).max((0, 2))))
    pk = np.abs(fw[:, k]).max() / np.abs(ref[:, k]).max()
    a_ok = err.max() <= 0.05
    ok &= a_ok
    print(f"  {'PASS' if a_ok else 'FAIL'} injection: rel. L2 error max {err.max():.4f} (<= 0.05), "
          f"at the focus z = {z[iz][k]*1e3:.1f} mm {err[k]:.4f}; focal peak ratio {pk:.4f}")

    # B
    _, rs, _ = H.read_records(os.path.join(work, "slab"))
    n = min(rs["xz"].shape[0], rec["xz"].shape[0])
    d = rs["xz"][:n] - rec["xz"][:n]
    i_slab = int(round((zs - g.z0) / g.dx))
    seg = d[:, g.i_sheet + 3: i_slab - 2, :]
    seg = seg * np.hanning(seg.shape[0])[:, None, None] * np.hanning(seg.shape[1])[None, :, None]
    e = np.abs(np.fft.fftn(seg, axes=(0, 1))) ** 2
    sg = np.broadcast_to(np.fft.fftfreq(seg.shape[0])[:, None, None]
                         * np.fft.fftfreq(seg.shape[1])[None, :, None], e.shape)
    db = 10 * np.log10(e[sg < 0].sum() / e[sg > 0].sum())
    b_ok = db <= -35.0
    ok &= b_ok
    print(f"  {'PASS' if b_ok else 'FAIL'} transparency: +z energy between sheet and slab {db:.1f} dB "
          f"of the reflected energy (<= -35)")

    # C
    _, rl, _ = H.read_records(os.path.join(work, "lossy"))
    jc = g.nx // 2
    i1, i2 = int(np.argmin(abs(z - 2e-3))), int(np.argmin(abs(z - 14e-3)))
    fl = lambda r: band_fluence(r["xz"][:, [i1, i2], jc], dt, 0.5 * F0, 1.5 * F0)
    wl, ll = fl(rec), fl(rl)
    meas = (ll[1] / ll[0]) / (wl[1] / wl[0])
    alpha = A0 * (F0 / 1e6) ** YPOW * 100 / H.NEPER_DB
    want = np.exp(-2 * alpha * (z[i2] - z[i1]))
    c_ok = abs(meas / want - 1) <= 0.05
    ok &= c_ok
    print(f"  {'PASS' if c_ok else 'FAIL'} attenuation: fundamental fluence falls by {meas:.4f} over "
          f"{(z[i2]-z[i1])*1e3:.1f} mm, power law {want:.4f} ({100*(meas/want-1):+.1f} %, within 5)")
    print("PASS plane hand-off" if ok else "FAIL plane hand-off")
    return 0 if ok else 1


if __name__ == "__main__":
    warnings.simplefilter("ignore", UserWarning)
    if len(sys.argv) > 2:
        os.makedirs(sys.argv[2], exist_ok=True)
        sys.exit(main(sys.argv[1], sys.argv[2]))
    with tempfile.TemporaryDirectory() as tmp:
        sys.exit(main(sys.argv[1], tmp))
