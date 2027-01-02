import numpy as np
from cinrad.utils import vert_integrated_liquid, vert_integrated_liquid_py, echo_top, echo_top_py


def test_vil():
    a = np.arange(0, 27, 1, dtype=np.double).reshape(3, 3, 3)
    b = np.broadcast_to(np.arange(0, 3), (3, 3))
    b = np.ascontiguousarray(b, dtype=np.double)
    c = np.arange(0, 3, 1, dtype=np.double)

    vil = vert_integrated_liquid(a, b, c)

    true_vil = np.array(
        [
            [0.0, 0.00141174, 0.00322052],
            [0.0, 0.00209499, 0.0047792],
            [0.0, 0.00310893, 0.00709224],
        ]
    )
    assert np.allclose(vil, true_vil)

def test_vil_cy2py():
    a = np.arange(0, 64, 1, dtype=np.double).reshape(4, 4, 4)
    b = np.broadcast_to(np.arange(0, 4), (4, 4))
    b = np.ascontiguousarray(b, dtype=np.double)
    c = np.arange(0, 4, 1, dtype=np.double)

    vil = vert_integrated_liquid(a, b, c)
    vil2 = vert_integrated_liquid_py(a, b, c)
    assert np.allclose(vil, vil2)

def test_et():
    a = np.arange(0, 27, 1, dtype=np.double).reshape(3, 3, 3)
    b = np.broadcast_to(np.arange(0, 3), (3, 3))
    b = np.ascontiguousarray(b, dtype=np.double)
    c = np.arange(0, 3, 1, dtype=np.double)

    et = echo_top(a, b, c, 0)

    true_et = np.array(
        [
            [0.0, 0.03495832023191273, 0.070034287522649],
            [0.0, 0.03495832023191273, 0.070034287522649],
            [0.0, 0.03495832023191273, 0.070034287522649],
        ]
    )
    assert np.array_equal(et, true_et)

def test_et_cy2py():
    a = np.arange(0, 64, 1, dtype=np.double).reshape(4, 4, 4)
    b = np.broadcast_to(np.arange(0, 4), (4, 4))
    b = np.ascontiguousarray(b, dtype=np.double)
    c = np.arange(0, 4, 1, dtype=np.double)

    et = echo_top(a, b, c, 0)
    et2 = echo_top_py(a, b, c, 0)

    assert np.array_equal(et, et2)


def test_quick_vild_no_echo_in_lower_tilt():
    from xarray import Dataset, DataArray
    from cinrad.calc import quick_vil, quick_vild

    azimuth = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    distance = np.arange(1, 11, dtype=np.double)
    vol = list()
    # no echo (NaN) in the lowest tilt, echo in the two above
    for elev, ref_value in zip([0.5, 1.5, 2.4], [np.nan, 40.0, 45.0]):
        ref = np.full((360, 10), ref_value)
        ds = Dataset(
            {
                "REF": DataArray(
                    ref, coords=[azimuth, distance], dims=["azimuth", "distance"]
                )
            }
        )
        ds.attrs = dict(
            range=10,
            tangential_reso=1.0,
            elevation=elev,
            site_longitude=120.0,
            site_latitude=30.0,
        )
        vol.append(ds)

    vil = quick_vil(vol)["VIL"].values
    vild = quick_vild(vol)["VILD"].values
    assert np.isfinite(vil[0, 4])
    # the empty tilt counts as no echo, as in quick_vil
    col = np.array([0.0, 40.0, 45.0]).reshape(3, 1, 1)
    true_vild = vert_integrated_liquid(
        col, np.array([[5.0]]), np.array([0.5, 1.5, 2.4]), density=True
    )[0, 0]
    assert np.isclose(vild[0, 4], true_vild)
