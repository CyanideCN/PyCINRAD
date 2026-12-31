from io import BytesIO

import numpy as np
import pytest

from cinrad.calc import quick_cr
from cinrad.io import _dtype as fmt
from cinrad.io.level2 import StandardData


def record(dtype, **fields):
    data = np.zeros(1, dtype=dtype)
    for name, value in fields.items():
        data[name] = value
    return data.tobytes()


def volume(rows, elevation=0.5, product=2):
    buf = BytesIO()
    buf.write(record(fmt.SDD_header, magic_number=0x4D545352, generic_type=1))
    buf.write(record(fmt.SDD_site, frequency=2800, Latitude=30, Longitude=110))
    buf.write(record(fmt.SDD_task, cut_number=1))
    buf.write(record(fmt.SDD_cut, elev=elevation, log_reso=1000, dop_reso=1000))
    for i, row in enumerate(rows):
        buf.write(
            record(
                fmt.SDD_rad_header,
                elevation_number=1,
                elevation=elevation,
                azimuth=i * 360 / len(rows),
                moment_number=int(row is not None),
                radial_state=4 if i == len(rows) - 1 else (3 if i == 0 else 1),
            )
        )
        if row is not None:
            buf.write(
                record(
                    fmt.SDD_mom_header,
                    data_type=product,
                    scale=2,
                    offset=10,
                    bin_length=1,
                    block_length=len(row),
                )
            )
            buf.write(row)
    buf.seek(0)
    return StandardData(buf)


@pytest.mark.parametrize("gap", [0, 1, 2])
@pytest.mark.parametrize("missing", [None, b""])
def test_missing_ref(gap, missing):
    rows = [bytes([20, 22]), bytes([30, 32])]
    rows.insert(gap, missing)
    (tilt,) = volume(rows).iter_tilt(2, "REF")
    np.testing.assert_allclose(tilt.azimuth, np.deg2rad([0, 120, 240]))
    expected = [[5, 6], [10, 11]]
    expected.insert(gap, [np.nan, np.nan])
    np.testing.assert_allclose(tilt.REF, expected)


def test_absent_ref():
    assert list(volume([None, b""]).iter_tilt(2, "REF")) == []


def test_quick_cr_different_ray_counts():
    (low,) = volume([bytes([20, 20])] * 4).iter_tilt(2, "REF")
    (high,) = volume([bytes([30, 30])] * 8, elevation=1.5).iter_tilt(2, "REF")
    cr = quick_cr([low, high], resolution=(7, 5))
    assert cr.CR.dims == ("latitude", "longitude")
    assert cr.CR.shape == (5, 7)
    np.testing.assert_allclose(cr.CR, 10)


def test_velocity_gaps_are_not_range_folded():
    radar = volume([None, bytes([1, 22]), b"", None], product=3)
    (tilt,) = radar.iter_tilt(2, "VEL")
    assert tilt.VEL.shape == (4, 2)
    assert tilt.VEL.values[1, 1] == 6
    assert tilt.RF.values[1, 0] == 1
    assert np.isnan(tilt.RF.values[[0, 2, 3]]).all()


def test_partial_sweep_composite():
    rows = [bytes([30, 30])] * 156
    rows[39] = b""
    (low,) = volume(rows).iter_tilt(2, "REF")
    assert low.REF.shape == (156, 2)
    assert np.isnan(low.REF.values[39]).all()
    (high,) = volume([bytes([20, 20])] * 4, elevation=1.5).iter_tilt(2, "REF")
    cr = quick_cr([low, high], resolution=(5, 5))
    assert cr.CR.values[2, -1] == 5
    assert cr.CR.values[2, 0] == 10
