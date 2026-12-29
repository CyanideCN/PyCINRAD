import numpy as np
import pytest
from xarray import Dataset

import cinrad.calc as calc


def _make_volume(n_tilt: int = 3, n_az: int = 36, n_dist: int = 60):
    """Build a synthetic polar volume that looks like radar data."""
    rng = np.random.default_rng(0)
    rl = []
    for k in range(n_tilt):
        ref = rng.random((n_az, n_dist)) * 50.0
        hgt = np.zeros((n_az, n_dist))
        lon = 111.0 + np.linspace(0, 1, n_dist)[None, :]
        lat = 25.5 + np.linspace(0, 0.5, n_dist)[None, :]
        ds = Dataset(
            {
                "REF": (["azimuth", "distance"], ref),
                "height": (["azimuth", "distance"], hgt),
            }
        )
        ds["longitude"] = (["azimuth", "distance"], np.broadcast_to(lon, (n_az, n_dist)))
        ds["latitude"] = (["azimuth", "distance"], np.broadcast_to(lat, (n_az, n_dist)))
        ds.attrs = dict(
            elevation=k * 0.5,
            tangential_reso=0.25,
            range=230,
            site_name="TEST",
            site_code="TEST",
            scan_time="2020-01-01 00:00:00",
            site_longitude=111.0,
            site_latitude=25.5,
        )
        rl.append(ds)
    return rl


def _patch_grid(monkeypatch, calls=None):
    """Replace the KDTree based interpolation with a cheap placeholder grid."""

    def _grid_2d(data, x, y, x_out=None, y_out=None, resolution=(30, 30)):
        if calls is not None:
            calls.append(1)
        if x_out is None:
            x_out = np.linspace(np.min(x), np.max(x), resolution[0])
        if y_out is None:
            y_out = np.linspace(np.min(y), np.max(y), resolution[1])
        return np.zeros((len(y_out), len(x_out))), x_out, y_out

    monkeypatch.setattr(calc, "grid_2d", _grid_2d)


def test_vcs_section_dims(monkeypatch):
    _patch_grid(monkeypatch)
    vcs = calc.VCS(_make_volume())
    sec = vcs.get_section(
        start_cart=(111.0, 25.5), end_cart=(112.0, 26.0), spacing=40
    )
    assert sec["REF"].dims == ("tilt", "distance")
    assert sec["x_cor"].dims == ("tilt", "distance")
    assert sec["y_cor"].dims == ("tilt", "distance")
    assert sec["REF"].shape == (3, 40)
    # One tilt must be a single cross-section profile, and one distance
    # index must hold one value per tilt.
    assert sec["REF"].isel(tilt=0).shape == (40,)
    assert sec["REF"].isel(distance=0).shape == (3,)


def test_vcs_geocoor_calls_grid_2d_once_per_tilt(monkeypatch):
    calls = []
    _patch_grid(monkeypatch, calls)
    calc.VCS(_make_volume(n_tilt=3))
    # one interpolation for the data field and one for the height field per tilt
    assert len(calls) == 6
