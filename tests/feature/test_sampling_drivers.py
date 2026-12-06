"""Tests for the sampling-driver seam (issue #1758).

A sampling reader gets its **own** entry-point group rather than reusing the mesh one. Two reasons,
both verified: a ``read_file`` in ``pyramids.feature`` calling ``mesh_drivers()`` in
``netcdf/ugrid/_drivers.py`` is an upward import that closes an import cycle, and the repo already
runs one registry per domain (``pyramids.raster_drivers`` / ``pyramids.vector_drivers`` /
``pyramids.mesh_drivers``) over shared machinery in ``base/_driver_discovery.py``, so a fourth
group costs a protocol and a group string, not a reimplementation.
"""

import numpy as np
import pytest

from pyramids.feature import FeatureCollection
from pyramids.feature._sampling_drivers import (
    ENTRY_POINT_GROUP,
    SAMPLING_DRIVER_API_VERSION,
    _validate,
    clear_driver_cache,
    resolve_driver,
    sampling_drivers,
)
from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis


def _stations() -> FeatureCollection:
    """Two named gauges."""
    collection = FeatureCollection.from_xyz([0.0, 1.0], [0.0, 1.0], crs=4326)
    collection["name"] = ["a", "b"]
    return collection


def _dataset() -> SamplingDataset:
    """A minimal valid dataset for a stub driver to return."""
    variable = SamplingVariable(
        name="level", location="station", shape=(2, 2), _data=np.zeros((2, 2))
    )
    return SamplingDataset(
        stations=_stations(),
        cross_sections=None,
        variables={"level": variable},
        axis=SeriesAxis(values=np.arange(2.0)),
    )


class _GoodDriver:
    """A conforming stub, declaring its claims as class attributes."""

    name = "stub"
    long_name = "Stub sampling reader"
    api_version = SAMPLING_DRIVER_API_VERSION
    suffixes = (".stub",)
    schemes = ()
    capabilities = frozenset({"read"})
    extra = None

    @classmethod
    def can_open(cls, source):
        return str(source).endswith(".stub")

    def read(self, path, lazy=True, **options):
        return _dataset()


class TestTheGroupIsItsOwn:
    """The seam must not be the mesh one."""

    def test_the_entry_point_group_is_the_sampling_one(self):
        """A plugin registers under this, so the string is the contract."""
        assert ENTRY_POINT_GROUP == "pyramids.sampling_drivers", ENTRY_POINT_GROUP

    def test_the_group_is_not_the_mesh_group(self):
        """Reusing `pyramids.mesh_drivers` was rejected -- it cannot even import."""
        from pyramids.netcdf.ugrid._drivers import ENTRY_POINT_GROUP as MESH_GROUP

        assert ENTRY_POINT_GROUP != MESH_GROUP

    def test_the_module_does_not_import_netcdf(self):
        """The whole reason for a separate group: `feature` importing `netcdf` closes a cycle.

        Importing the sampling driver module must not drag ``pyramids.netcdf`` in, or the cycle
        this design exists to avoid is back.
        """
        import subprocess
        import sys

        code = (
            "import pyramids.feature._sampling_drivers as m, sys; "
            "print('pyramids.netcdf' in sys.modules)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert result.stdout.strip() == "False", result.stdout

    def test_mesh_driver_is_untouched_by_this_change(self):
        """`MeshDriver.read`'s union was NOT widened; no existing driver is affected."""
        import inspect

        from pyramids.netcdf.ugrid._drivers import MeshDriver

        annotation = str(inspect.signature(MeshDriver.read).return_annotation)
        assert "Sampling" not in annotation, annotation


class TestDiscovery:
    """A bare install registers nothing, and the registry is a cached copy."""

    def test_a_bare_install_has_no_sampling_drivers(self):
        """Nothing ships one yet, so discovery must return empty rather than fail."""
        clear_driver_cache()
        assert sampling_drivers() == {}

    def test_the_registry_is_a_copy(self):
        """Mutating the returned mapping must not corrupt the cache for the next caller."""
        clear_driver_cache()
        first = sampling_drivers()
        first["injected"] = _GoodDriver
        assert "injected" not in sampling_drivers()

    def test_resolving_an_unknown_driver_names_it(self):
        """A typo in `driver=` must be findable from the message."""
        clear_driver_cache()
        with pytest.raises(Exception, match="nonexistent"):
            resolve_driver("nonexistent")


class TestConformance:
    """The validator pins this hook's contract, reusing the shared checker."""

    def test_a_conforming_driver_validates(self):
        """The stub is the reference shape a plugin author copies."""
        assert _validate(_GoodDriver) is None

    def test_a_wrong_api_version_is_rejected(self):
        """An API bump must stop an old plugin loading, not half-work."""

        class Old(_GoodDriver):
            api_version = SAMPLING_DRIVER_API_VERSION + 1

        assert _validate(Old) is not None

    def test_a_driver_without_the_read_capability_is_rejected(self):
        """A sampling driver that cannot read has nothing to contribute."""

        class NoRead(_GoodDriver):
            capabilities = frozenset()

        assert _validate(NoRead) is not None

    def test_a_driver_claiming_neither_suffix_nor_scheme_is_rejected(self):
        """Nothing could ever route to it, so loading it would be dead weight."""

        class Unroutable(_GoodDriver):
            suffixes = ()
            schemes = ()

        assert _validate(Unroutable) is not None


class TestDispatch:
    """`SamplingDataset.read_file` goes through the registry."""

    def test_read_file_dispatches_to_a_named_driver(self, monkeypatch):
        """The driver's return value is what comes back, unchanged.

        Registered through the real registry rather than by patching `read_file` itself -- a test
        that monkeypatches the method it is testing proves nothing about dispatch.
        """
        clear_driver_cache()
        monkeypatch.setattr(
            "pyramids.feature._sampling_drivers._REGISTRY", {"stub": _GoodDriver}
        )
        result = SamplingDataset.read_file("gauges.stub", driver="stub")
        assert isinstance(result, SamplingDataset)
        assert result.station_names == ["a", "b"], result.station_names

    def test_read_file_without_a_driver_is_refused_while_none_are_installed(self):
        """With an empty registry there is nothing to guess, so the message must say so."""
        clear_driver_cache()
        with pytest.raises(Exception, match="(?i)driver"):
            SamplingDataset.read_file("gauges.stub")

    def test_read_options_reach_the_driver(self, monkeypatch):
        """Format-specific settings must arrive uninterpreted, not be swallowed."""
        seen = {}

        class Recorder(_GoodDriver):
            def read(self, path, lazy=True, **options):
                seen.update(options)
                return _dataset()

        clear_driver_cache()
        monkeypatch.setattr(
            "pyramids.feature._sampling_drivers._REGISTRY", {"stub": Recorder}
        )
        SamplingDataset.read_file("gauges.stub", driver="stub", station_group="obs")
        assert seen == {"station_group": "obs"}, seen

    def test_a_driver_returning_the_wrong_type_is_refused_at_the_seam(
        self, monkeypatch
    ):
        """A misbehaving plugin should fail here, naming itself, not somewhere downstream.

        Without the check the wrong object propagates and the eventual AttributeError points at
        innocent code, with nothing naming the driver that produced it.
        """

        class Wrong(_GoodDriver):
            def read(self, path, lazy=True, **options):
                return {"not": "a dataset"}

        clear_driver_cache()
        monkeypatch.setattr(
            "pyramids.feature._sampling_drivers._REGISTRY", {"stub": Wrong}
        )
        with pytest.raises(TypeError, match="stub"):
            SamplingDataset.read_file("gauges.stub", driver="stub")


class TestReentrantDiscovery:
    """A plugin that calls ``sampling_drivers()`` during its own import must not deadlock."""

    def test_a_reentrant_call_sees_the_partial_registry(self, monkeypatch):
        """Discovery holds no lock while importing third-party code, and marks itself thread-local.

        A plugin whose module body calls back into ``sampling_drivers()`` gets the mapping built so
        far rather than blocking on the publish lock or re-entering discovery.
        """
        import pyramids.feature._sampling_drivers as module

        clear_driver_cache()
        partial = {"half_built": _GoodDriver}
        monkeypatch.setattr(module._IN_PROGRESS, "resolved", partial, raising=False)
        assert module.sampling_drivers() == partial

    def test_the_reentrant_view_is_a_copy(self, monkeypatch):
        """Mutating what a re-entrant caller sees must not corrupt the registry being built."""
        import pyramids.feature._sampling_drivers as module

        clear_driver_cache()
        partial = {"half_built": _GoodDriver}
        monkeypatch.setattr(module._IN_PROGRESS, "resolved", partial, raising=False)
        module.sampling_drivers()["injected"] = _GoodDriver
        assert "injected" not in partial, (
            "the caller mutated the registry under construction"
        )
