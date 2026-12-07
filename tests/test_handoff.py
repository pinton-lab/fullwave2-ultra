"""CPU gates for fullwave2_ultra.handoff (no solver binary needed).

The plane source is checked against closed forms: a normal plane wave must be
driven with 2 CFL p delayed by dT/2, an oblique one with the extra cos(theta)
of the velocity drive, and a Fullwave grid wider than the hand-off window must
receive nothing outside it. The heat formula is checked on a tone.
"""
import numpy as np
import pytest

from fullwave2_ultra import handoff as H

C, RHO, F0 = 1500.0, 1000.0, 1.0e6


def _handoff(p, dX, dT):
    nX, nY, nT = p.shape
    x = (np.arange(nX) - nX // 2) * dX
    y = (np.arange(nY) - nY // 2) * dX
    tau = (np.arange(nT) - nT // 2) * dT
    return H.Handoff(p=p.astype(np.float32), x=x, y=y, tau=tau, dX=dX, dY=dX, dT=dT,
                     z_plane=0.0, f0=F0, c=C, rho=RHO, beta=0.0, alpha0=0.0, y_pow=1.0)


def _burst(t, f0=F0, ncyc=6):
    w = ncyc / f0
    return np.where(np.abs(t) < w / 2, np.cos(np.pi * t / w) ** 2 * np.sin(2 * np.pi * f0 * t), 0.0)


def _drive(h, g):
    S, f, nt_pad = H.plane_source_spectrum(h, g, edge_taper=0.0)
    return np.fft.irfft(S, n=nt_pad * g.up, axis=2) * g.up       # (nx, ny, nt) at g.dT from tau[0]


def test_normal_plane_wave_drive():
    dT = 1 / (F0 * 32)
    tau = (np.arange(512) - 256) * dT
    p = np.broadcast_to(_burst(tau), (16, 16, 512))
    h = _handoff(p, 0.5e-3, dT)
    g = H.plan_grid(h, ppw=12, z_end=5e-3, lateral=(4e-3, 4e-3), n_harm=2)
    s = _drive(h, g)[g.nx // 2, g.ny // 2]
    t = h.tau[0] + np.arange(s.size) * g.dT
    want = 2 * g.cfl_water * _burst(t - g.dT / 2)
    assert np.abs(s - want).max() < 2e-3 * np.abs(want).max()


def test_oblique_plane_wave_has_cos_theta():
    # one lateral period across the window -> an exactly periodic oblique wave
    nX, dX = 32, 0.25e-3
    kx = 2 * np.pi * 2 / (nX * dX)
    dT = 1 / (F0 * 32); nT = 2048
    tau = (np.arange(nT) - nT // 2) * dT
    x = (np.arange(nX) - nX // 2) * dX
    k = 2 * np.pi * F0 / C
    sin_t = kx / k
    assert 0.3 < sin_t < 0.9
    p = _burst(tau[None, :] - x[:, None] * sin_t / C, ncyc=40)[:, None, :] * np.ones((1, 8, 1))
    h = _handoff(p, dX, dT)
    g = H.plan_grid(h, ppw=12, z_end=5e-3, lateral=(3e-3, 1e-3), n_harm=2)
    sv = _drive(h, g)[g.nx // 2, g.ny // 2]
    h2 = h
    S, f, nt_pad = H.plane_source_spectrum(h2, g, drive="pressure", edge_taper=0.0)
    sp = (np.fft.irfft(S, n=nt_pad * g.up, axis=2) * g.up)[g.nx // 2, g.ny // 2]
    ratio = np.sqrt((sv ** 2).sum() / (sp ** 2).sum())
    # the 40-cycle burst is narrow-band, so cos(theta) at f0 holds to a few 1e-3
    assert abs(ratio - np.sqrt(1 - sin_t ** 2)) < 5e-3


def test_no_periodic_copies_outside_window():
    dT = 1 / (F0 * 32)
    tau = (np.arange(256) - 128) * dT
    x = (np.arange(16) - 8) * 0.5e-3
    env = np.exp(-(x / 1.5e-3) ** 2)
    p = env[:, None, None] * env[None, :, None] * _burst(tau)[None, None, :]
    h = _handoff(p, 0.5e-3, dT)
    g = H.plan_grid(h, ppw=12, z_end=5e-3, lateral=(24e-3, 24e-3), n_harm=2)   # 3x the window
    S, _, _ = H.plane_source_spectrum(h, g, edge_taper=0.0)
    e = (np.abs(S) ** 2).sum(2)
    outside = (g.xs()[:, None] < h.x[0]) | (g.xs()[:, None] > h.x[-1]) \
        | (g.ys()[None, :] < h.y[0]) | (g.ys()[None, :] > h.y[-1])
    assert e[outside].max() == 0.0
    assert e[g.nx // 2, g.ny // 2] > 0


def test_time_step_is_integer_fraction_and_cfl_bound():
    dT = 1 / (F0 * 64)
    h = _handoff(np.zeros((8, 8, 64)), 0.5e-3, dT)
    for cmax in (None, 3000.0):
        g = H.plan_grid(h, ppw=6, cfl=0.3, c_max=cmax, z_end=5e-3, lateral=(2e-3, 2e-3))
        assert abs(h.dT / g.dT - g.up) < 1e-9
        assert g.cfl_max <= 0.3 + 1e-12
        assert abs(g.z0 + g.i_sheet * g.dx - h.z_plane) < 1e-12
        assert g.xs()[g.nx // 2] == 0.0


def test_low_ppw_harmonic_warns():
    h = _handoff(np.zeros((8, 8, 64)), 0.5e-3, 1 / (F0 * 64))
    with pytest.warns(UserWarning, match="points per wavelength"):
        H.plan_grid(h, ppw=6, n_harm=2, z_end=5e-3, lateral=(2e-3, 2e-3))


def test_heat_of_a_tone():
    # a tone of amplitude A for N periods deposits 2 alpha * A^2/(2 rho c) * T
    f, A, dt = 2.0e6, 3.0e5, 1 / (2.0e6 * 40)
    n = 40 * 50
    p = A * np.sin(2 * np.pi * f * np.arange(n) * dt)[:, None]
    a0, y = 0.5, 1.1                                     # dB/cm/MHz^y
    Q = H.heat_per_burst(p, dt, np.array([a0]), np.array([y]), np.array([RHO]), np.array([C]))
    alpha = a0 * 2.0 ** y * 100 / H.NEPER_DB
    want = 2 * alpha * A ** 2 / (2 * RHO * C) * n * dt
    assert abs(Q[0] / want - 1) < 1e-6


def test_frame_times():
    meta = dict(grid=dict(dT=1e-8), modT=3, source=dict(tau_first=-1e-6))
    t = H.frame_times(meta, 2)
    assert np.allclose(t, -1e-6 + np.array([4, 7]) * 1e-8)
