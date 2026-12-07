# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Gianmarco Pinton
"""Plane-field hand-off into a 3-D Fullwave 2 Ultra run, and back out.

A one-way solver (for example an angular-spectrum march) computes a field up
to a plane z = z_plane in a homogeneous fluid and writes p(x, y, tau) there,
tau = t - z_plane/c. This module injects that field into a 3-D Fullwave deck
and reads the results back out. The solver itself is application-agnostic:
the medium is a callable, and nothing here knows about skulls or focusing.

Injection
---------
The field enters through a one-cell sheet of the ADDITIVE pressure channel
(icc_add / icmat_add, ncoords = 0). The additive channel superimposes, so the
sheet is transparent: waves reflected downstream (by a skull, for example)
pass back through it into the absorbing boundary behind it, and are not
re-reflected. A sheet driven by s per step radiates s/(2 CFL) to EACH side
(docs/io_contract.md, tests/check_addsrc_greens.py), and its jump condition is
on the normal velocity. Driving it with

    s = 2 CFL rho c u_z,     u_z = p k_z / (rho omega) per plane-wave component,

therefore launches the forward field exactly, at every angle, with no
obliquity correction. The backward half leaves through the boundary behind the
sheet. The sheet's wave arrives half a step early (leapfrog stagger); the drive
is delayed by dT/2 to cancel it.

Resampling
----------
Band-limited throughout. The hand-off is Fourier-transformed in t (rfft) and,
per kept frequency bin, in x and y (fft2). The lateral field is evaluated on the
Fullwave grid by an explicit inverse DFT (separable matrices, exact
trigonometric interpolation of the periodic band-limited field). The Fullwave
time step is chosen as dT_handoff / up with an integer up, so the time axis is
an exact zero-padded inverse rfft. A raised-cosine low-pass in f between f_max
and f_stop removes content the grid cannot carry; evanescent components are
dropped.

Attenuation
-----------
A lossy medium runs on ``bench_3d_opt_splat`` with the per-cell power law
alpha(f) = alpha0 f^y given as ``alpha_coeff.dat`` / ``alpha_power.dat`` /
``f0.dat`` plus one of the settings files in ``params/`` (see the README). The
default is the ``author`` file, calibrated from f0 to 2 f0, which covers the
second harmonic. A lossless medium runs on ``bench_3d_opt``.

Heat
----
The energy absorbed per unit volume per burst, for the attenuation law
alpha(f) in Np/m, is

    Q(x) = (4 / rho c) * integral_0^inf alpha(f, x) |P(x, f)|^2 df,

P the Fourier transform of the recorded pressure, over the recorded band.
Energy pushed above the grid's band by shock formation is not in Q.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, asdict, field
from typing import Callable, Optional

import numpy as np

from . import io_dat, sim

NEPER_DB = 8.685889638


# --------------------------------------------------------------------------
# hand-off file
# --------------------------------------------------------------------------
@dataclass
class Handoff:
    p: np.ndarray            # (nX, nY, nT) Pa, forward-going, on z = z_plane
    x: np.ndarray
    y: np.ndarray
    tau: np.ndarray          # tau = t - z_plane / c
    dX: float
    dY: float
    dT: float
    z_plane: float
    f0: float
    c: float
    rho: float
    beta: float
    alpha0: float            # dB/cm/MHz^y
    y_pow: float
    meta: dict = field(default_factory=dict)


def load_handoff(path) -> Handoff:
    d = np.load(path, allow_pickle=False)
    need = ("p", "x", "y", "tau", "dX", "dY", "dT", "z_plane", "f0",
            "c", "rho", "beta", "alpha0", "y_pow")
    miss = [k for k in need if k not in d.files]
    if miss:
        raise ValueError(f"{path}: hand-off file lacks {miss}")
    p = np.asarray(d["p"], np.float32)
    x, y, tau = (np.asarray(d[k], float) for k in ("x", "y", "tau"))
    if p.shape != (x.size, y.size, tau.size):
        raise ValueError(f"p {p.shape} does not match axes {(x.size, y.size, tau.size)}")
    for ax, dd, name in ((x, float(d["dX"]), "x"), (y, float(d["dY"]), "y"),
                         (tau, float(d["dT"]), "tau")):
        if not np.allclose(np.diff(ax), dd, rtol=1e-6, atol=0):
            raise ValueError(f"{name} axis is not uniform with step {dd}")
    if "direction" in d.files and str(d["direction"]) != "+z":
        raise ValueError(f"direction {d['direction']!r}; only +z is supported")
    meta = {k: (d[k].item() if d[k].ndim == 0 else None) for k in d.files
            if k not in need and d[k].ndim == 0}
    return Handoff(p=p, x=x, y=y, tau=tau, dX=float(d["dX"]), dY=float(d["dY"]),
                   dT=float(d["dT"]), z_plane=float(d["z_plane"]), f0=float(d["f0"]),
                   c=float(d["c"]), rho=float(d["rho"]), beta=float(d["beta"]),
                   alpha0=float(d["alpha0"]), y_pow=float(d["y_pow"]), meta=meta)


def handoff_alias_angle(h: Handoff, f: float) -> float:
    """Steepest angle (degrees) at which the hand-off grid samples frequency f
    without lateral aliasing: sin(theta) <= c / (2 f dX)."""
    return float(np.degrees(np.arcsin(min(1.0, h.c / (2 * f * max(h.dX, h.dY))))))


# --------------------------------------------------------------------------
# media
# --------------------------------------------------------------------------
def water_like(h: Handoff) -> dict:
    """The medium the hand-off says is on the plane."""
    return dict(c=h.c, rho=h.rho, beta=h.beta, alpha0=h.alpha0, y=h.y_pow)


def layered_medium(upstream: dict, layers=()) -> Callable:
    """A flat-layered medium along z. ``layers`` is a sequence of
    (z_from, props) with props a dict(c, rho, beta, alpha0, y); each applies from
    z_from to the next z_from. Returns medium(Z, X, Y) -> dict of arrays."""
    layers = sorted(layers, key=lambda t: t[0])

    def medium(Z, X, Y):
        shape = np.broadcast(Z, X, Y).shape
        out = {k: np.full(shape, float(v)) for k, v in upstream.items()}
        Zb = np.broadcast_to(Z, shape)
        for z0, props in layers:
            m = Zb >= z0
            for k, v in props.items():
                out[k][m] = v
        return out
    return medium


# --------------------------------------------------------------------------
# grid
# --------------------------------------------------------------------------
@dataclass
class Stage2Grid:
    dx: float
    dT: float
    up: int                  # dT = dT_handoff / up
    nz: int                  # interior cells along z (solver axis i)
    nx: int                  # interior cells along x (solver axis j)
    ny: int                  # interior cells along y (solver axis k)
    z0: float                # z of interior i = 0
    x0: float                # x of interior j = 0
    y0: float                # y of interior k = 0
    i_sheet: int             # interior i of the injection sheet (z = z_plane)
    cfl_water: float
    cfl_max: float
    f_max: float
    f_stop: float

    def z(self):
        return self.z0 + self.dx * np.arange(self.nz)

    def xs(self):
        return self.x0 + self.dx * np.arange(self.nx)

    def ys(self):
        return self.y0 + self.dx * np.arange(self.ny)


def plan_grid(h: Handoff, *, ppw=6.0, cfl=0.30, c_max=None, n_harm=2,
              z_end=None, z_back=None, lateral=None, energy_frac=0.999,
              margin=1.0e-3) -> Stage2Grid:
    """Choose the Fullwave grid.

    ppw     points per wavelength at f0 in the hand-off medium.
    cfl     realized Courant number at c_max (the fastest material), so a bone
            region never exceeds it.
    n_harm  harmonics carried: the low-pass passes up to (n_harm + 0.25) f0 and
            stops at (n_harm + 0.75) f0.
    z_end   last z of the interior (m).
    z_back  water kept behind the sheet before the boundary layer (m); default
            ten cells.
    lateral (Lx, Ly) interior widths centred on the beam axis, or None to take
            the hand-off's energy footprint (energy_frac) plus ``margin``.
    """
    c = h.c
    c_max = c if c_max is None else max(c, float(c_max))
    dx = c / (h.f0 * ppw)
    dT_max = cfl * dx / c_max
    up = int(np.ceil(h.dT / dT_max - 1e-9))
    dT = h.dT / up
    if z_end is None:
        raise ValueError("z_end is required")
    z_back = 10 * dx if z_back is None else float(z_back)
    i_sheet = int(np.ceil(z_back / dx))
    z0 = h.z_plane - i_sheet * dx
    nz = i_sheet + int(np.ceil((z_end - h.z_plane) / dx)) + 1
    if lateral is None:
        e = (h.p.astype(np.float64) ** 2).sum(axis=2)
        ex, ey = e.sum(1), e.sum(0)

        def span(prof, ax):
            cs = np.cumsum(prof) / prof.sum()
            lo = ax[np.searchsorted(cs, (1 - energy_frac) / 2)]
            hi = ax[min(np.searchsorted(cs, 1 - (1 - energy_frac) / 2), ax.size - 1)]
            return 2 * max(abs(lo), abs(hi)) + 2 * margin
        Lx, Ly = span(ex, h.x), span(ey, h.y)
    else:
        Lx, Ly = lateral
    nx = int(np.ceil(Lx / dx)) | 1          # odd, so the axis is a cell
    ny = int(np.ceil(Ly / dx)) | 1
    f_max = (n_harm + 0.25) * h.f0
    f_stop = (n_harm + 0.75) * h.f0
    ppw_top = c / (n_harm * h.f0 * dx)
    if ppw_top < 5.0:
        import warnings
        warnings.warn(f"harmonic {n_harm} is sampled at {ppw_top:.1f} points per wavelength "
                      f"(ppw={ppw:g} at f0): it is injected and propagated, but its "
                      "amplitude and phase are not accurate at that sampling (measured 8-10 % "
                      "high at 3 ppw). Lower n_harm or raise ppw if that harmonic matters.", stacklevel=2)
    return Stage2Grid(dx=dx, dT=dT, up=up, nz=nz, nx=nx, ny=ny, z0=z0,
                      x0=-(nx // 2) * dx, y0=-(ny // 2) * dx, i_sheet=i_sheet,
                      cfl_water=c * dT / dx, cfl_max=c_max * dT / dx,
                      f_max=f_max, f_stop=f_stop)


# --------------------------------------------------------------------------
# source
# --------------------------------------------------------------------------
def _tukey(n, frac):
    w = np.ones(n)
    m = int(frac * n / 2)
    if m > 0:
        r = 0.5 * (1 - np.cos(np.pi * np.arange(m) / m))
        w[:m] = r
        w[-m:] = r[::-1]
    return w


def plane_source_spectrum(h: Handoff, g: Stage2Grid, *, drive="velocity",
                          edge_taper=0.05, pad_frac=0.25):
    """Complex spectrum of the sheet drive s on the Fullwave lateral grid.

    Returns (S, f, nt_pad) with S (nx, ny, nF) complex64 = the rfft (in the
    hand-off's own time sampling, length nt_pad) of the per-step drive, already
    multiplied by 2 CFL (and by k_z/k for drive='velocity'), low-passed, and
    delayed by dT/2. Column order is the hand-off tau order, starting at tau[0].
    """
    nX, nY, nT = h.p.shape
    p = h.p.astype(np.float64)
    p = p * _tukey(nX, edge_taper)[:, None, None] * _tukey(nY, edge_taper)[None, :, None]
    nt_pad = int(nT * (1 + pad_frac))
    nt_pad += nt_pad % 2
    Pt = np.fft.rfft(p, n=nt_pad, axis=2)
    f = np.fft.rfftfreq(nt_pad, h.dT)
    keep = np.flatnonzero((f > 0) & (f < g.f_stop))
    w = np.ones(keep.size)
    fk = f[keep]
    roll = (fk > g.f_max)
    w[roll] = 0.5 * (1 + np.cos(np.pi * (fk[roll] - g.f_max) / (g.f_stop - g.f_max)))
    kx = 2 * np.pi * np.fft.fftfreq(nX, h.dX)
    ky = 2 * np.pi * np.fft.fftfreq(nY, h.dY)
    k2 = kx[:, None] ** 2 + ky[None, :] ** 2
    # inverse-DFT matrices onto the Fullwave lateral grid (exact for the
    # periodic, band-limited field); 1/n carries the ifft normalisation
    Ex = np.exp(1j * np.outer(g.xs() - h.x[0], kx)) / nX
    Ey = np.exp(1j * np.outer(g.ys() - h.y[0], ky)) / nY
    # the DFT is periodic: a Fullwave grid wider than the hand-off window would
    # receive copies of the beam. Outside the window the drive is zero.
    Ex[(g.xs() < h.x[0]) | (g.xs() > h.x[-1])] = 0
    Ey[(g.ys() < h.y[0]) | (g.ys() > h.y[-1])] = 0
    S = np.zeros((g.nx, g.ny, f.size), np.complex64)
    two_cfl = 2 * g.cfl_water
    for b, fb, wb in zip(keep, fk, w):
        A = np.fft.fft2(Pt[:, :, b])
        kk = 2 * np.pi * fb / h.c
        prop = k2 < kk ** 2
        if drive == "velocity":
            fac = np.where(prop, np.sqrt(np.clip(kk ** 2 - k2, 0, None)) / kk, 0.0)
        elif drive == "pressure":
            fac = prop.astype(float)
        else:
            raise ValueError(drive)
        A *= fac * two_cfl * wb * np.exp(-1j * 2 * np.pi * fb * g.dT / 2)
        S[:, :, b] = (Ex @ A @ Ey.T).astype(np.complex64)
    return S, f, nt_pad


def write_plane_source(rundir, h: Handoff, g: Stage2Grid, mext: int, *,
                       drive="velocity", rel_floor=1e-6, chunk=4096):
    """Write icc_add.dat / icmat_add.dat (time-major) / ncoords_add / nTic_add
    for the sheet at interior i = g.i_sheet covering the whole lateral interior.

    Returns dict(n_lead, nTic, tau_first, ...) with tau_first the retarded time
    tau (at z_plane) of Fullwave step 0, so step n is at tau_first + n dT."""
    S, f, nt_pad = plane_source_spectrum(h, g, drive=drive)
    up = g.up
    n_full = nt_pad * up
    nb = S.shape[2]
    N = g.nx * g.ny
    Sf = S.reshape(N, nb)
    # pass 1: envelope in time, to trim leading/trailing zeros
    env = np.zeros(n_full)
    for a in range(0, N, chunk):
        blk = np.zeros((min(chunk, N - a), n_full // 2 + 1), np.complex128)
        blk[:, :nb] = Sf[a:a + chunk]
        s = np.fft.irfft(blk, n=n_full, axis=1) * up
        np.maximum(env, np.abs(s).max(axis=0), out=env)
    pk = env.max()
    if pk == 0:
        raise ValueError("the hand-off field is zero after filtering")
    on = np.flatnonzero(env > rel_floor * pk)
    lead = 2                                    # column 0 is never injected
    n_a, n_b = int(on[0]), int(on[-1]) + 1
    nTic = lead + (n_b - n_a)
    path = os.path.join(rundir, "icmat_add.dat")
    out = np.memmap(path, dtype=np.float32, mode="w+", shape=(nTic, N))
    out[:lead] = 0
    for a in range(0, N, chunk):
        blk = np.zeros((min(chunk, N - a), n_full // 2 + 1), np.complex128)
        blk[:, :nb] = Sf[a:a + chunk]
        s = np.fft.irfft(blk, n=n_full, axis=1) * up
        out[lead:, a:a + blk.shape[0]] = s[:, n_a:n_b].T.astype(np.float32)
    out.flush()
    del out
    jj, kk = np.meshgrid(np.arange(g.nx), np.arange(g.ny), indexing="ij")
    ii = np.full(jj.size, g.i_sheet)
    io_dat.write_coords_3d(os.path.join(rundir, "icc_add.dat"),
                           ii + mext - 1, jj.ravel() + mext - 1, kk.ravel() + mext - 1)
    io_dat.write_int(os.path.join(rundir, "ncoords_add.dat"), N)
    io_dat.write_int(os.path.join(rundir, "nTic_add.dat"), nTic)
    tau_first = h.tau[0] + (n_a - lead) * g.dT
    return dict(ncoords_add=N, nTic_add=nTic, tau_first=float(tau_first),
                drive=drive, peak_drive=float(pk), file_GB=nTic * N * 4 / 1e9)


# --------------------------------------------------------------------------
# deck
# --------------------------------------------------------------------------
def _record_coords(g: Stage2Grid, record, handback_z):
    """Interior (i, j, k) coords to record, and an index of what is what."""
    blocks, index, n = [], {}, 0
    jc, kc = g.nx // 2, g.ny // 2
    if "xz" in record:
        ii, jj = np.meshgrid(np.arange(g.nz), np.arange(g.nx), indexing="ij")
        blocks.append(np.stack([ii.ravel(), jj.ravel(), np.full(ii.size, kc)], 1))
        index["xz"] = [n, n + ii.size, g.nz, g.nx]; n += ii.size
    elif "axis" in record:
        ii = np.arange(g.nz)
        blocks.append(np.stack([ii, np.full(ii.size, jc), np.full(ii.size, kc)], 1))
        index["axis"] = [n, n + ii.size, g.nz]; n += ii.size
    if "yz" in record:
        ii, kk = np.meshgrid(np.arange(g.nz), np.arange(g.ny), indexing="ij")
        blocks.append(np.stack([ii.ravel(), np.full(ii.size, jc), kk.ravel()], 1))
        index["yz"] = [n, n + ii.size, g.nz, g.ny]; n += ii.size
    for zb in handback_z or ():
        ib = int(round((zb - g.z0) / g.dx))
        if not 0 <= ib < g.nz:
            raise ValueError(f"hand-back plane z={zb} is outside the domain")
        jj, kk = np.meshgrid(np.arange(g.nx), np.arange(g.ny), indexing="ij")
        blocks.append(np.stack([np.full(jj.size, ib), jj.ravel(), kk.ravel()], 1))
        if f"plane@{ib}" in index:
            raise ValueError(f"two hand-back planes fall on the same cell row {ib}")
        index[f"plane@{ib}"] = [n, n + jj.size, g.nx, g.ny]; n += jj.size
    return np.concatenate(blocks, 0), index


PARAMS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "params")


def write_attenuation_maps(rundir, alpha0_ext, y_ext, f0, *, settings="author"):
    """Write the power-law attenuation inputs of ``bench_3d_opt_splat``:
    alpha_coeff.dat, alpha_power.dat (EXTENDED grid, like c.dat), f0.dat and
    attenuation_parameters.dat. ``settings`` is 'author' (f0 to 2 f0),
    'centered' (f0/sqrt(2) to sqrt(2) f0) or a path to a settings file."""
    y_ext = np.asarray(y_ext, float)
    lossy = np.asarray(alpha0_ext) > 0
    if lossy.any() and (y_ext[lossy].min() < 0 or y_ext[lossy].max() > 1.7):
        raise ValueError("the exponent y must lie in [0, 1.7] on attenuating cells")
    src = settings if os.path.exists(str(settings)) else os.path.join(
        PARAMS_DIR, f"attenuation_parameters_{settings}_v1.dat")
    if not os.path.exists(src):
        raise FileNotFoundError(f"attenuation settings file not found: {src}")
    io_dat.write_map_3d(os.path.join(rundir, "alpha_coeff.dat"), np.asarray(alpha0_ext, float))
    io_dat.write_map_3d(os.path.join(rundir, "alpha_power.dat"), y_ext)
    io_dat.write_float(os.path.join(rundir, "f0.dat"), float(f0))
    shutil.copyfile(src, os.path.join(rundir, "attenuation_parameters.dat"))
    return dict(settings=os.path.basename(src))


def estimate(g: Stage2Grid, mext: int, nT: int, ncoordsout: int, modT: int,
             nTic: int = 0) -> dict:
    ncell = (g.nz + 2 * mext) * (g.nx + 2 * mext) * (g.ny + 2 * mext)
    gen = ncoordsout * (nT // modT) * 4
    return dict(cells=ncell, field_GB=80 * ncell / 1e9, genout_GB=gen / 1e9,
                source_file_GB=g.nx * g.ny * nTic * 4 / 1e9,
                gpu_GB=(80 * ncell + gen + min(1 << 30, g.nx * g.ny * nTic * 4)) / 1e9,
                wall_s_est=ncell * nT / 5.8e9)


def build_stage2(handoff, out_dir, *, medium: Optional[Callable] = None, ppw=6.0,
                 cfl=0.30, c_max=None, n_harm=2, z_end_after_focus=5e-3,
                 z_focus=None, z_end=None, z_back=None, lateral=None,
                 record=("xz",), handback_z=(), t_tail=2e-6, drive="velocity",
                 nbdy=20, attenuation_settings="author",
                 extra_writer: Optional[Callable] = None, dry_run=False) -> dict:
    """Write a complete 3-D deck in ``out_dir`` and return its metadata.

    medium(Z, X, Y) -> dict(c, rho, beta, alpha0 [dB/cm/MHz^y], y) on the
    interior grid (broadcast arrays). Default: the hand-off medium everywhere.
    The end of the domain is z_end, or z_focus + z_end_after_focus.
    ``nbdy`` is the width of the absorbing sponge on every face, in cells.
    ``extra_writer(rundir, meta, maps_ext)`` may add further solver input files.
    """
    h = handoff if isinstance(handoff, Handoff) else load_handoff(handoff)
    if z_end is None:
        zf = z_focus if z_focus is not None else h.meta.get("z_focus")
        if zf is None:
            raise ValueError("give z_end, or z_focus (+ z_end_after_focus)")
        z_end = float(zf) + z_end_after_focus
    medium = medium or layered_medium(water_like(h))
    # c_max needs the medium; probe it on a coarse line first
    g0 = plan_grid(h, ppw=ppw, cfl=cfl, c_max=c_max, n_harm=n_harm, z_end=z_end,
                   z_back=z_back, lateral=lateral)
    Z = g0.z()[:, None, None]; X = g0.xs()[None, :, None]; Y = g0.ys()[None, None, :]
    m = medium(Z, X, Y)
    cm = float(np.max(m["c"]))
    g = plan_grid(h, ppw=ppw, cfl=cfl, c_max=max(cm, c_max or 0), n_harm=n_harm,
                  z_end=z_end, z_back=z_back, lateral=lateral)
    if (g.nz, g.nx, g.ny) != (g0.nz, g0.nx, g0.ny):
        raise RuntimeError("grid changed with c_max")
    shape = (g.nz, g.nx, g.ny)
    maps = {k: np.broadcast_to(np.asarray(v, float), shape) for k, v in m.items()}
    if not np.allclose(maps["c"][g.i_sheet], h.c) or not np.allclose(maps["rho"][g.i_sheet], h.rho):
        raise ValueError("the medium at the sheet differs from the hand-off medium")
    near = slice(0, g.i_sheet + 7)
    if any(np.any(maps[k][near] != maps[k][g.i_sheet]) for k in ("c", "rho", "beta", "alpha0")):
        raise ValueError("the sheet needs homogeneous medium for >= 6 cells downstream "
                         "and all of the water behind it")
    c_min = float(np.min(maps["c"]))
    dur_src = (h.tau[-1] - h.tau[0])
    T = dur_src + 1.3 * (z_end - h.z_plane) / c_min + t_tail
    nT = int(np.ceil(T / g.dT))
    modT = max(1, int(np.floor(1.0 / (6 * g.f_stop * g.dT))))
    outc, index = _record_coords(g, record, handback_z)
    os.makedirs(out_dir, exist_ok=True)
    lossy = bool(np.any(maps["alpha0"] > 0))
    meta = dict(grid=asdict(g), nT=nT, modT=modT, record_index=index,
                handoff=dict(z_plane=h.z_plane, f0=h.f0, c=h.c, rho=h.rho, dT=h.dT,
                             dX=h.dX, dY=h.dY, shape=list(h.p.shape),
                             meta={k: v for k, v in h.meta.items()
                                   if isinstance(v, (int, float, str, bool))}),
                z_end=z_end, drive=drive, lossy=lossy, nbdy=nbdy,
                binary="bench_3d_opt_splat" if lossy else "bench_3d_opt")
    if dry_run:
        mext = nbdy + 8
        meta["estimate"] = estimate(g, mext, nT, outc.shape[0], modT,
                                    nTic=int(dur_src / g.dT))
        return meta
    sm = sim.write_fullwave_sim_3d(
        out_dir, h.c, 2 * np.pi * h.f0, nT * g.dT, h.c / (h.f0 * g.dx), g.cfl_water,
        dict(cmap=maps["c"], rmap=maps["rho"], nmap=maps["beta"],
             amap=np.zeros(shape)),
        np.zeros((0, 3), int), outc, 1, modT, nbdy=nbdy, cfl_check="ignore")
    mext = sm["mext"]
    if abs(sm["dT"] - g.dT) > 1e-6 * g.dT or abs(sm["dX"] - g.dx) > 1e-9 * g.dx:
        raise RuntimeError(f"writer realized dT={sm['dT']}, dX={sm['dX']}; planned {g.dT}, {g.dx}")
    io_dat.write_int(os.path.join(out_dir, "nT.dat"), nT)
    src = write_plane_source(out_dir, h, g, mext, drive=drive)
    pad = lambda a: np.pad(np.asarray(a, float), mext, mode="edge")
    if lossy:
        meta["attenuation"] = write_attenuation_maps(out_dir, pad(maps["alpha0"]), pad(maps["y"]),
                                                     h.f0, settings=attenuation_settings)
    if extra_writer is not None:
        meta["extra"] = extra_writer(out_dir, dict(meta, mext=mext), {k: pad(v) for k, v in maps.items()})
    np.savez_compressed(os.path.join(out_dir, "stage2_maps.npz"),
                        **{k: np.asarray(v, np.float32) for k, v in maps.items()})
    meta.update(mext=mext, source=src, solver_meta={k: (v if not isinstance(v, np.generic) else v.item())
                                                     for k, v in sm.items()},
                estimate=estimate(g, mext, nT, outc.shape[0], modT, src["nTic_add"]))
    with open(os.path.join(out_dir, "stage2_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=float)
    return meta


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
def gpu_free_GB():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    res = {}
    for line in out.strip().splitlines():
        i, tot, used = (float(v) for v in line.split(","))
        res[int(i)] = (tot - used) / 1024
    return res


def run_deck(out_dir, *, gpu=None, binary=None, bin_dir=None, margin_GB=1.5,
             unlimited_materials=False):
    """Run the deck. ``unlimited_materials`` passes --unlimited-materials to the
    attenuating solver, for media with more than 65535 distinct materials."""
    meta = json.load(open(os.path.join(out_dir, "stage2_meta.json")))
    need = meta["estimate"]["gpu_GB"] + margin_GB
    free = gpu_free_GB()
    env_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if gpu is None and env_gpu.strip().isdigit():
        gpu = int(env_gpu)                      # the caller already chose a device
    if gpu is None:
        ok = [i for i, v in sorted(free.items(), key=lambda t: -t[1]) if v >= need]
        if not ok:
            raise RuntimeError(f"needs {need:.1f} GB; free per GPU {free}")
        gpu = ok[0]
    elif free.get(gpu, 0) < need:
        raise RuntimeError(f"GPU {gpu} has {free.get(gpu, 0):.1f} GB free, needs {need:.1f}")
    name = binary or meta["binary"]
    if bin_dir is None:
        from . import solver
        exe = str(solver.resolve_binary(name))       # the package's usual lookup
    else:
        exe = os.path.join(bin_dir, name)
    exe = os.path.abspath(exe)                        # the solver runs with cwd = out_dir
    if not os.path.exists(exe):
        raise FileNotFoundError(f"solver binary not found: {exe}")
    t0 = time.time()
    with open(os.path.join(out_dir, "solve.log"), "w") as log:
        cmd = [exe] + (["--unlimited-materials"] if unlimited_materials and meta.get("lossy") else [])
        r = subprocess.run(cmd, cwd=out_dir, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
    wall = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"solver failed ({r.returncode}); see {out_dir}/solve.log")
    meta["run"] = dict(gpu=int(gpu), wall_s=wall, binary=exe)
    with open(os.path.join(out_dir, "stage2_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=float)
    return meta


def run_stage2(handoff_npz, out_dir, *, gpu=None, **kw):
    """Build, run and post-process one stage-2 simulation."""
    build_stage2(handoff_npz, out_dir, **kw)
    run_deck(out_dir, gpu=gpu)
    return postprocess_stage2(out_dir)


# --------------------------------------------------------------------------
# outputs
# --------------------------------------------------------------------------
def frame_times(meta, nframes):
    """Retarded time tau (at z_plane) of each genout frame. Frame f holds
    p^{(f+1) modT + 1}; step n is at tau_first + n dT."""
    g, modT = meta["grid"], meta["modT"]
    n = (np.arange(nframes) + 1) * modT + 1
    return meta["source"]["tau_first"] + n * g["dT"]


def read_records(out_dir):
    meta = json.load(open(os.path.join(out_dir, "stage2_meta.json")))
    nout = int(io_dat.read_int(os.path.join(out_dir, "ncoordsout.dat")))
    gen = io_dat.read_genout(os.path.join(out_dir, "genout.dat"), nout)
    out = {}
    for name, idx in meta["record_index"].items():
        a, b = idx[0], idx[1]
        out[name] = gen[:, a:b].reshape((gen.shape[0],) + tuple(idx[2:]))
    return meta, out, frame_times(meta, gen.shape[0])


def heat_per_burst(p, dt, alpha0_dbcm, y, rho, c, f_cut=None):
    """Q = (4 / rho c) int_0^inf alpha(f) |P(f)|^2 df  [J/m^3], time on axis 0.
    alpha0 in dB/cm/MHz^y (arrays broadcast against p[0])."""
    nt = p.shape[0]
    P = np.fft.rfft(p.astype(np.float64), axis=0) * dt
    f = np.fft.rfftfreq(nt, dt)
    df = 1.0 / (nt * dt)
    a0 = np.asarray(alpha0_dbcm, float) * 100.0 / NEPER_DB       # Np/m at 1 MHz
    fm = (f / 1e6).reshape((-1,) + (1,) * (p.ndim - 1))
    w = np.where(f > 0, 1.0, 0.0).reshape(fm.shape)
    if f_cut is not None:
        w = w * (f <= f_cut).reshape(fm.shape)
    alpha = a0[None] * np.power(fm, np.asarray(y, float)[None]) * w
    return 4.0 / (np.asarray(rho) * np.asarray(c)) * (alpha * np.abs(P) ** 2).sum(0) * df


def postprocess_stage2(out_dir, *, z_focus=None, masks: Optional[dict] = None,
                       harmonics=(1, 2, 3)):
    """Axis peak pressures, focal waveform, time-integrated intensity and heat
    on the x-z slice; heat split by material mask. Writes stage2_results.npz and
    stage2_summary.json in out_dir."""
    meta, rec, tau = read_records(out_dir)
    g = meta["grid"]
    if "xz" not in rec:
        raise ValueError("postprocess needs the x-z slice record")
    # Upstream of the sheet the field is the sheet's backward half (a mirror
    # image of the beam, on its way into the boundary), not part of the result.
    i0 = g["i_sheet"] + 1
    pxz = rec["xz"][:, i0:]                           # (nt, nz - i0, nx)
    dt = meta["modT"] * g["dT"]
    z = g["z0"] + g["dx"] * np.arange(i0, g["nz"])
    x = g["x0"] + g["dx"] * np.arange(g["nx"])
    mp = np.load(os.path.join(out_dir, "stage2_maps.npz"))
    kc = g["ny"] // 2
    sl = {k: mp[k][i0:, :, kc] for k in mp.files}
    jc = g["nx"] // 2
    ax = pxz[:, :, jc]
    ppos, pneg = ax.max(0), ax.min(0)
    iz_f = int(np.argmax(ppos)) if z_focus is None else int(np.argmin(np.abs(z - z_focus)))
    I_int = (pxz.astype(np.float64) ** 2).sum(0) * dt / (sl["rho"] * sl["c"])
    Q = heat_per_burst(pxz, dt, sl["alpha0"], sl["y"], sl["rho"], sl["c"])
    f0 = meta["handoff"]["f0"]
    F = np.fft.rfft(ax.astype(np.float64), axis=0) * dt
    ff = np.fft.rfftfreq(ax.shape[0], dt)
    harm = {}
    for n in harmonics:
        b = (ff > (n - 0.5) * f0) & (ff < (n + 0.5) * f0)
        harm[n] = 2 * (np.abs(F[b]) ** 2).sum(0) / (ax.shape[0] * dt)   # int p^2 dt in the band, Pa^2 s
    masks = masks or {}
    split = {}
    for name, mk in masks.items():
        mk = (mk[:, :, kc] if mk.ndim == 3 else mk)[i0:]
        split[name] = dict(Q_slice_integral_J_per_m=float((Q * mk).sum() * g["dx"] ** 2),
                           Q_max_J_per_m3=float((Q * mk).max()) if mk.any() else 0.0)
    np.savez_compressed(os.path.join(out_dir, "stage2_results.npz"), z=z, x=x, tau=tau,
                        ppos_axis=ppos, pneg_axis=pneg, focal_waveform=ax[:, iz_f],
                        I_int_xz=I_int.astype(np.float32), Q_xz=Q.astype(np.float32),
                        **{f"harm{n}_p2dt_axis": v for n, v in harm.items()})
    summ = dict(z_peak=float(z[iz_f]), ppos_peak=float(ppos[iz_f]), pneg_peak=float(pneg[iz_f]),
                Q_max_J_per_m3=float(Q.max()), split=split,
                heat_formula="(4/rho c) int alpha(f)|P(f)|^2 df on the recorded band; "
                             "excludes energy lost above the grid band")
    with open(os.path.join(out_dir, "stage2_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    return summ


def export_handback(out_dir, path, z_index=None, *, c=None, rho=None, beta=None,
                    alpha0=None, y_pow=None):
    """Write a recorded x-y plane as a hand-off file for a downstream one-way
    solver: p(x, y, tau) with tau = t - z/c for the medium on that plane.

    The plane holds forward AND backward waves. x = y = 0 is at index n // 2;
    ``tau`` is the true retarded time of each sample and is NOT centred on
    index n // 2, so a reader that rebuilds tau from the index must take the
    offset from the file's ``tau`` array."""
    meta, rec, tau_s = read_records(out_dir)
    keys = [k for k in rec if k.startswith("plane@")]
    if not keys:
        raise ValueError("no hand-back plane was recorded (build with handback_z=...)")
    key = keys[0] if z_index is None else f"plane@{z_index}"
    ib = int(key.split("@")[1])
    g = meta["grid"]
    mp = np.load(os.path.join(out_dir, "stage2_maps.npz"))
    pick = lambda name, v: float(mp[name][ib, g["nx"] // 2, g["ny"] // 2]) if v is None else v
    c, rho, beta = pick("c", c), pick("rho", rho), pick("beta", beta)
    alpha0, y_pow = pick("alpha0", alpha0), pick("y", y_pow)
    zb = g["z0"] + ib * g["dx"]
    p = np.moveaxis(rec[key], 0, -1)                   # (nx, ny, nt)
    # retarded time at the hand-back plane: tau_b = t - zb/c_b, t = tau_s + z_plane/c_w
    t = tau_s + meta["handoff"]["z_plane"] / meta["handoff"]["c"]
    tau_b = t - zb / c
    dt = meta["modT"] * g["dT"]
    x = g["x0"] + g["dx"] * np.arange(g["nx"])
    y = g["y0"] + g["dx"] * np.arange(g["ny"])
    np.savez_compressed(path, p=p.astype(np.float32), x=x, y=y, tau=tau_b, dX=g["dx"],
                        dY=g["dx"], dT=dt, z_plane=zb, f0=meta["handoff"]["f0"], c=c,
                        rho=rho, beta=beta, alpha0=alpha0, y_pow=y_pow, direction="+z",
                        convention="p(x,y,tau), tau = t - z_plane/c, Fullwave hand-back; "
                                   "contains forward AND backward waves at this plane",
                        note="axis at index n//2")
    return path
