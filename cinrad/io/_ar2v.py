# -*- coding: utf-8 -*-
# Author: PyCINRAD Developers

import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, List, Union

import numpy as np
import xarray as xr

from cinrad._typing import Number_T
from cinrad.error import RadarDecodeError
from cinrad.io.base import RadarBase, prepare_file
from cinrad.io.level2 import CinradReader, infer_type
from cinrad.projection import get_coordinate, height


class _AR2VData(CinradReader):
    r"""Reader for Archive II volumes containing Message 31 radials."""

    def __init__(self, file: Any):
        RadarBase.__init__(self)
        self.radartype = "SA"
        with prepare_file(file) as f:
            self.code, _ = infer_type(f, Path(file).name)
            f.seek(0)
            self._AR2V_reader(f)
        self.name = self.code
        self.stationlon = self.site_info["longitude"]
        self.stationlat = self.site_info["latitude"]
        self.radarheight = self.site_info["height"]

    def _AR2V_reader(self, f: Any):
        from metpy.io import Level2File

        class ArchiveLevel2(Level2File):
            RANGE_FOLD = -np.inf

        archive = ArchiveLevel2(BytesIO(f.read()))
        sweeps = [sweep for sweep in archive.sweeps if sweep]
        if not sweeps or any(not hasattr(sweep[0], "moments") for sweep in sweeps):
            raise RadarDecodeError("No AR2V Message 31 sweeps")
        volume = next(
            (ray.vol_consts for sweep in sweeps for ray in sweep if ray.vol_consts),
            None,
        )
        if volume is None:
            raise RadarDecodeError("Missing AR2V volume metadata")
        self.scantime = archive.dt.replace(tzinfo=datetime.timezone.utc)
        self.archive_station_id = self.decode(archive.vol_hdr.stid)
        self.code = self.code or self.archive_station_id
        self.site_info = {
            "longitude": volume.lon,
            "latitude": volume.lat,
            "height": volume.site_amsl + volume.feedhorn_agl,
        }
        self.task_name = "VCP{}".format(volume.vcp)
        self.el = np.array(
            [np.median([ray.header.el_angle for ray in sweep]) for sweep in sweeps]
        )
        self.nyquist_v = np.full(len(sweeps), np.nan)
        self.data = {}
        self._gate_geometry = {}
        self._range_fold = {}
        for tilt, sweep in enumerate(sweeps):
            scan = {"azimuth": np.deg2rad([ray.header.az_angle for ray in sweep])}
            self.data[tilt] = scan
            speeds = [ray.radial_consts.nyq_vel for ray in sweep if ray.radial_consts]
            if speeds:
                nyquist = np.median(speeds)
                # Older RSHI records contain invalid low Nyquist values.
                if nyquist > 0 and (
                    self.archive_station_id != "RSHI" or nyquist >= 2.56
                ):
                    self.nyquist_v[tilt] = nyquist
            moments = {key for ray in sweep for key in ray.moments}
            for key in sorted(moments):
                product = self.decode(key)
                rows = [
                    (i, ray.moments[key])
                    for i, ray in enumerate(sweep)
                    if key in ray.moments
                ]
                geometries = {
                    (header.first_gate, header.gate_width) for _, (header, _) in rows
                }
                if len(geometries) != 1:
                    raise RadarDecodeError(
                        "Inconsistent AR2V range geometry for {}".format(product)
                    )
                first_gate, spacing = geometries.pop()
                if spacing <= 0:
                    raise RadarDecodeError(
                        "Invalid AR2V gate spacing for {}".format(product)
                    )
                self._gate_geometry[tilt, product] = (first_gate, spacing)
                ngates = max(len(vals) for _, (_, vals) in rows)
                values = np.full((len(sweep), ngates), np.nan)
                for i, (_, vals) in rows:
                    values[i, : len(vals)] = vals
                scan[product] = np.ma.masked_invalid(values)
                if product in ["VEL", "SW"]:
                    rf = np.ma.masked_not_equal(np.isneginf(values).astype(float), 1)
                    self._range_fold[tilt, product] = rf
                    if product == "VEL":
                        scan["RF"] = rf
            if (
                "VEL" in scan
                and "SW" in scan
                and scan["VEL"].shape == scan["SW"].shape
                and self._gate_geometry[tilt, "VEL"] == self._gate_geometry[tilt, "SW"]
            ):
                # Match CinradReader when both moments share their range gates.
                self._range_fold[tilt, "SW"] = scan["RF"]
        self.azimuth = np.concatenate([scan["azimuth"] for scan in self.data.values()])
        self.angleindex_r = [i for i in self.data if "REF" in self.data[i]]
        self.angleindex_v = self.available_tilt("VEL")
        self.Rreso = np.nan
        self.Vreso = np.nan
        if self.angleindex_r:
            self.Rreso = self._gate_geometry[self.angleindex_r[0], "REF"][1]
        if self.angleindex_v:
            self.Vreso = self._gate_geometry[self.angleindex_v[0], "VEL"][1]

    def available_tilt(self, product: str) -> List[int]:
        return [i for i in self.data if product in self.data[i]]

    def get_raw(
        self, tilt: int, drange: Number_T, dtype: str
    ) -> Union[np.ndarray, tuple]:
        if dtype not in self.data[tilt]:
            raise RadarDecodeError("Invalid product name")
        start, reso = self._gate_geometry[tilt, dtype]
        self.tilt, self.drange, self.elev = tilt, drange, self.el[tilt]
        data = self.data[tilt][dtype]
        distance = start + np.arange(data.shape[1]) * reso
        count = np.searchsorted(distance, drange, side="right")
        self._distance = distance[:count]
        rf = self._range_fold.get((tilt, dtype))
        if rf is not None:
            rf = rf[:, :count]
            return np.ma.masked_where(~np.ma.getmaskarray(rf), data[:, :count]), rf
        return data[:, :count]

    def _get_resolution(self, tilt: int, dtype: str) -> Number_T:
        try:
            return self._gate_geometry[tilt, dtype][1]
        except KeyError:
            raise RadarDecodeError("Invalid product name")

    def get_data(self, tilt: int, drange: Number_T, dtype: str) -> xr.Dataset:
        ds = super().get_data(tilt, drange, dtype)
        ds.attrs["range"] = int(np.round(self._distance[-1])) if self._distance.size else 0
        return ds

    def projection(self, reso: float, h_offset: bool = False) -> tuple:
        theta = self.get_azimuth_angles(self.tilt)
        r = self._distance
        lonx, latx = get_coordinate(
            r, theta, self.elev, self.stationlon, self.stationlat, h_offset=h_offset
        )
        hght = height(r, self.elev, self.radarheight) * np.ones(theta.size)[:, np.newaxis]
        return lonx, latx, hght, r, theta

    def iter_tilt(self, drange: Number_T, dtype: str):
        for i in self.available_tilt(dtype):
            yield self.get_data(i, drange, dtype)
