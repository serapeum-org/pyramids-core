"""`trace_streamlines` and `trace_particles` on a mesh, beside the raster's own (#1923)."""

from __future__ import annotations

import cftime
import numpy as np
import pandas as pd
import pytest
from geopandas import GeoDataFrame
from shapely.geometry import Point

from pyramids.dataset import Dataset, GeoReference
from pyramids.feature import FeatureCollection
from pyramids.netcdf.ugrid import MeshDataset
from tests.netcdf.ugrid.conftest import make_square_row

pytestmark = pytest.mark.core

CELL = 1000.0
GAP = -9999.0


def _grid(u, v, *, location="face", epsg=32631, cell=CELL, origin=(0.0, 0.0)):
    """A block of square faces carrying a flow; `u` and `v` may lead with a time axis.

    Row 0 of an array is the top one, as in a raster.
    """
    u, v = np.asarray(u, dtype="float64"), np.asarray(v, dtype="float64")
    rows, cols = u.shape[-2:]
    if location == "node":
        rows, cols = rows - 1, cols - 1
    x, y = np.meshgrid(np.arange(cols + 1.0), np.arange(rows, -1.0, -1.0))
    corner = (np.arange(rows)[:, None] * (cols + 1) + np.arange(cols)).ravel()
    return MeshDataset.from_arrays(
        node_x=origin[0] + cell * x.ravel(),
        node_y=origin[1] + cell * y.ravel(),
        face_node_connectivity=np.column_stack(
            [corner, corner + cols + 1, corner + cols + 2, corner + 1]
        ),
        data={
            "u": u.reshape(*u.shape[:-2], -1),
            "v": v.reshape(*v.shape[:-2], -1),
        },
        data_locations={"u": location, "v": location},
        epsg=epsg,
    )


def _start(*points):
    return pd.DataFrame(points, columns=["x", "y"])


def _end(paths, row=0):
    return np.array(paths.geometry.iloc[row].coords[-1])


class TestSteadyFlow:
    """A flow that does not change."""

    def test_a_uniform_flow_runs_straight_to_the_edge(self):
        mesh = _grid(np.full((5, 5), 10.0), np.zeros((5, 5)))
        paths = mesh.vector.trace_streamlines(
            "u", "v", seeds=_start((500.0, 2500.0)), duration=3600.0, step=10.0
        )
        assert isinstance(paths, FeatureCollection)
        coords = np.array(paths.geometry.iloc[0].coords)
        np.testing.assert_allclose(coords[:, 1], 2500.0)
        assert np.all(np.diff(coords[:, 0]) > 0)
        assert 4900.0 <= coords[-1, 0] <= 5000.0, "it stops within a step of the edge"

    def test_timestamps(self):
        mesh = _grid(np.full((5, 5), 1.0), np.zeros((5, 5)))
        paths = mesh.vector.trace_streamlines(
            "u", "v", seeds=_start((500.0, 2500.0)), duration=1000.0, step=300.0
        )
        assert paths["timestamps"].iloc[0] == [0.0, 250.0, 500.0, 750.0, 1000.0]
        assert paths.crs == mesh.crs

    @pytest.mark.parametrize("location", ["face", "node"])
    def test_an_orbit_agrees_with_the_raster(self, location):
        """A solid rotation is linear in space, which both sides interpolate exactly."""
        n = 20
        centre = np.arange(n) * CELL + CELL / 2
        x, y = np.meshgrid(centre, centre[::-1])
        spin = 2 * np.pi / 36000.0
        raster = Dataset.from_array(
            np.stack([-(y - 10000.0) * spin, (x - 10000.0) * spin]),
            geo_ref=GeoReference(
                top_left_corner=(0.0, n * CELL), cell_size=CELL, epsg=32631
            ),
            no_data_value=GAP,
        )
        if location == "node":
            side = np.arange(n + 1) * CELL
            x, y = np.meshgrid(side, side[::-1])
        mesh = _grid(-(y - 10000.0) * spin, (x - 10000.0) * spin, location=location)
        seed = GeoDataFrame(geometry=[Point(14000.0, 10000.0)], crs=32631)
        kwargs = {"seeds": seed, "duration": 36000.0, "step": 60.0}
        orbit = mesh.vector.trace_streamlines("u", "v", **kwargs)
        twin = raster.vector.trace_streamlines(**kwargs)
        np.testing.assert_allclose(_end(orbit), [14000.0, 10000.0], atol=0.5)
        np.testing.assert_allclose(
            np.array(orbit.geometry.iloc[0].coords),
            np.array(twin.geometry.iloc[0].coords),
            atol=0.5,
        )

    def test_degrees_agree_with_the_raster(self):
        """At 60 degrees north a metre is twice as many degrees of longitude."""
        u, v = np.full((10, 10), 5.0), np.full((10, 10), 5.0)
        mesh = _grid(u, v, epsg=4326, cell=0.1, origin=(5.0, 60.0))
        raster = Dataset.from_array(
            np.stack([u, v]),
            geo_ref=GeoReference(top_left_corner=(5.0, 61.0), cell_size=0.1, epsg=4326),
        )
        kwargs = {
            "seeds": GeoDataFrame(geometry=[Point(5.3, 60.3)], crs=4326),
            "duration": 3600.0,
            "step": 60.0,
        }
        np.testing.assert_allclose(
            _end(mesh.vector.trace_streamlines("u", "v", **kwargs)),
            _end(raster.vector.trace_streamlines(**kwargs)),
            atol=1e-9,
        )

    def test_the_chosen_step_on_a_mesh_in_degrees(self):
        """At 60 north a 0.1 degree face is about 7.9 km across, half of it 13 min at 5 m/s."""
        flow = np.full((5, 5), 5.0)
        mesh = _grid(flow, np.zeros((5, 5)), epsg=4326, cell=0.1, origin=(5.0, 60.0))
        paths = mesh.vector.trace_streamlines(
            "u", "v", seeds=_start((5.05, 60.25)), duration=3600.0
        )
        step = paths["timestamps"].iloc[0][1]
        assert 600.0 < step < 800.0

    def test_a_path_stops_at_a_gap(self):
        u = np.full((3, 5), 10.0)
        u[:, 3] = GAP
        mesh = _grid(u, np.zeros((3, 5)))
        mesh["u"].nodata = GAP
        paths = mesh.vector.trace_streamlines(
            "u", "v", seeds=_start((500.0, 1500.0)), duration=3600.0, step=10.0
        )
        assert 2900.0 <= _end(paths)[0] <= 3000.0

    def test_the_gap_does_not_slow_the_faces_beside_it(self):
        """Averaged in, one `-9999` would have thrown the parcel backwards."""
        u = np.full((3, 5), 10.0)
        u[:, 3] = GAP
        mesh = _grid(u, np.zeros((3, 5)))
        mesh["u"].nodata = GAP
        paths = mesh.vector.trace_streamlines(
            "u", "v", seeds=_start((500.0, 1500.0)), duration=200.0
        )
        np.testing.assert_allclose(_end(paths), [2500.0, 1500.0])

    def test_a_start_off_the_mesh_or_in_a_gap_gives_no_path(self):
        mesh = _grid(np.full((3, 3), 10.0), np.zeros((3, 3)))
        paths = mesh.vector.trace_streamlines(
            "u", "v", seeds=_start((-50.0, 0.0), (500.0, 500.0)), duration=60.0
        )
        assert len(paths) == 1

    def test_random_starts_can_be_repeated(self):
        vector = _grid(np.full((6, 6), 1.0), np.zeros((6, 6))).vector
        first, again, other = (
            vector.trace_streamlines("u", "v", seeds=5, duration=60.0, rng=seed)
            for seed in (1, 1, 2)
        )
        assert first.geometry.to_wkt().tolist() == again.geometry.to_wkt().tolist()
        assert first.geometry.to_wkt().tolist() != other.geometry.to_wkt().tolist()
        assert len(vector.trace_streamlines("u", "v", seeds=999, duration=60.0)) == 36

    def test_a_step_is_read_from_a_changing_flow(self):
        u = np.stack([np.full((3, 5), 1.0), np.full((3, 5), 2.0)])
        mesh = _grid(u, np.zeros_like(u))
        ends = [
            _end(
                mesh.vector.trace_streamlines(
                    "u",
                    "v",
                    seeds=_start((500.0, 1500.0)),
                    duration=100.0,
                    time_index=index,
                )
            )[0]
            for index in (0, 1)
        ]
        np.testing.assert_allclose(ends, [600.0, 700.0])

    def test_still_water_gives_a_path_that_goes_nowhere(self):
        mesh = _grid(np.zeros((3, 3)), np.zeros((3, 3)))
        paths = mesh.vector.trace_streamlines(
            "u", "v", seeds=_start((500.0, 500.0)), duration=60.0
        )
        assert paths.geometry.iloc[0].length == 0.0

    def test_one_fast_face_coarsens_the_chosen_step(self, monkeypatch):
        """A step the method chose is capped; one the caller chose is refused."""
        monkeypatch.setattr("pyramids.netcdf.ugrid.tracing._MAX_STEPS", 200)
        u = np.full((3, 3), 1e-3)
        u[0, 0] = 1e6
        vector = _grid(u, np.zeros((3, 3))).vector
        start = _start((2500.0, 500.0))
        paths = vector.trace_streamlines("u", "v", seeds=start, duration=86400.0)
        assert len(paths["timestamps"].iloc[0]) == 201
        with pytest.raises(ValueError, match="pass a larger step"):
            vector.trace_streamlines(
                "u", "v", seeds=start, duration=86400.0, step=0.001
            )


class TestChangingFlow:
    """A flow that is interpolated in time as well."""

    @staticmethod
    def _growing():
        u = np.stack([np.full((3, 20), 0.0), np.full((3, 20), 10.0)])
        return _grid(u, np.zeros_like(u))

    def test_agrees_with_the_raster(self):
        rows, cols = 3, 20
        raster = Dataset.from_array(
            np.stack([np.full((rows, cols), value) for value in (0.0, 10.0, 0.0)]),
            geo_ref=GeoReference(
                top_left_corner=(0.0, rows * CELL), cell_size=CELL, epsg=32631
            ),
        )
        seed = GeoDataFrame(geometry=[Point(1500.0, 1500.0)], crs=32631)
        kwargs = {"times": [0.0, 1800.0], "seeds": seed, "duration": 1800.0}
        path = self._growing().vector.trace_particles("u", "v", **kwargs)
        twin = raster.vector.trace_particles([0, 1], [2, 2], **kwargs)
        np.testing.assert_allclose(_end(path), [10500.0, 1500.0])
        np.testing.assert_allclose(_end(path), _end(twin))

    def test_backwards_returns_to_the_start(self):
        vector = self._growing().vector
        times = [0.0, 1800.0]
        back = vector.trace_particles(
            "u", "v", times, seeds=_start((10500.0, 1500.0)), duration=-1800.0
        )
        np.testing.assert_allclose(_end(back), [1500.0, 1500.0])
        assert back["timestamps"].iloc[0][-1] == -1800.0

    def test_the_path_ends_with_the_steps(self):
        path = self._growing().vector.trace_particles(
            "u", "v", [0.0, 1800.0], seeds=_start((1500.0, 1500.0)), duration=3600.0
        )
        assert path["timestamps"].iloc[0][-1] <= 1800.0

    def test_the_dates_of_the_steps_are_the_times(self):
        mesh = self._growing()
        stamps = list(
            np.array(["2020-01-01T00:00", "2020-01-01T00:30"], dtype="datetime64[ns]")
        )
        for name in ("u", "v"):
            mesh[name].attributes = {"time_values": stamps}
        path = mesh.vector.trace_particles(
            "u", "v", seeds=_start((1500.0, 1500.0)), duration=1800.0
        )
        np.testing.assert_allclose(_end(path), [10500.0, 1500.0])

    def test_model_calendar_dates(self):
        mesh = self._growing()
        stamps = [cftime.Datetime360Day(2020, 2, 30, 0, m) for m in (0, 30)]
        mesh["u"].attributes = {"time_values": stamps}
        path = mesh.vector.trace_particles(
            "u", "v", seeds=_start((1500.0, 1500.0)), duration=1800.0
        )
        np.testing.assert_allclose(_end(path), [10500.0, 1500.0])

    def test_an_epoch_origin_does_not_lose_the_last_step(self):
        """Seconds since 1970 are large enough for the added-up moment to overshoot."""
        origin = 1.6e9
        path = self._growing().vector.trace_particles(
            "u",
            "v",
            [origin, origin + 1800.0],
            seeds=_start((1500.0, 1500.0)),
            duration=1800.0,
            step=7.0,
        )
        assert path["timestamps"].iloc[0][-1] == pytest.approx(1800.0)


class TestRefusals:
    """Arguments and meshes neither tracer can follow."""

    FLOW = _grid(np.ones((2, 2)), np.zeros((2, 2)))

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"duration": 0.0}, "duration must be positive"),
            ({"duration": 1.0, "step": 0.0}, "step must be positive"),
            ({"duration": 1.0, "seeds": 0}, "seeds must be a positive count"),
        ],
    )
    def test_streamline_arguments(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            self.FLOW.vector.trace_streamlines("u", "v", **kwargs)

    def test_a_steady_flow_has_no_particles_to_follow(self):
        with pytest.raises(ValueError, match="at least two time steps"):
            self.FLOW.vector.trace_particles("u", "v", duration=1.0)
        with pytest.raises(ValueError, match="duration must be non-zero"):
            self.FLOW.vector.trace_particles("u", "v", duration=0.0)

    @pytest.mark.parametrize("times", [[0.0], [0.0, 0.0], [5.0, 1.0]])
    def test_times_that_do_not_fit(self, times):
        mesh = _grid(np.ones((2, 2, 2)), np.zeros((2, 2, 2)))
        with pytest.raises(ValueError, match="2 ascending values"):
            mesh.vector.trace_particles("u", "v", times, duration=1.0)

    @pytest.mark.parametrize("stamps", [None, [0, 1], ["a", "b"]])
    def test_steps_that_are_not_dates(self, stamps):
        mesh = _grid(np.ones((2, 2, 2)), np.zeros((2, 2, 2)))
        if stamps is not None:
            mesh["u"].attributes = {"time_values": stamps}
        with pytest.raises(ValueError, match="pass `times` in seconds"):
            mesh.vector.trace_particles("u", "v", duration=1.0)

    def test_components_that_do_not_pair_up(self):
        mesh = self.FLOW.variables.with_variable("w", np.zeros(9), location="node")
        with pytest.raises(ValueError, match="both be on the faces"):
            mesh.vector.trace_streamlines("u", "w", duration=1.0)
        mixed = _grid(np.ones((2, 2, 2)), np.zeros((2, 2, 2)))
        mixed = mixed.variables.with_variable("w", np.zeros(4))
        with pytest.raises(ValueError, match="same steps"):
            mixed.vector.trace_particles("u", "w", [0.0, 1.0], duration=1.0)

    def test_nothing_to_follow(self):
        mesh = _grid(np.full((2, 2), np.nan), np.zeros((2, 2)))
        with pytest.raises(ValueError, match="nothing to trace"):
            mesh.vector.trace_streamlines("u", "v", duration=1.0)

    def test_no_crs(self):
        mesh = make_square_row([1.0, 1.0])
        mesh._crs_wkt = mesh._cached_crs = None
        with pytest.raises(ValueError, match="needs a CRS"):
            mesh.vector.trace_streamlines("depth", "depth", duration=1.0)
