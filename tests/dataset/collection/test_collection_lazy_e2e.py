"""A stack-wide operation run by a dask worker, with the installed `pyramids-lazy` (#2060).

Marked `lazy`, so it runs only in the `e2e` environment, through the `lazy_workers` row of `tests.yml`.
"""

from __future__ import annotations

import pytest

from pyramids.dataset import Dataset
from pyramids.dataset.collection import _named_op
from pyramids.dataset.engines.analysis import _Analysis

pytestmark = pytest.mark.lazy


def test_a_dotted_operation_runs_in_a_worker_process(three_files, monkeypatch):
    """The graph carries the resolver and the path, never the bound engine method.

    An engine pickles as a placeholder without methods, so a graph that carried
    `dataset.analysis.stats` would fail here and pass under the threaded default. The method is
    broken in this process only, so a result shows that another one computed it.
    """
    dataset = Dataset.read_file(three_files[2])
    expected = dataset.analysis.stats()
    monkeypatch.setattr(_Analysis, "stats", None)
    deferred = _named_op("analysis.stats")(dataset, False)
    assert deferred.compute(scheduler="processes").equals(expected)


def test_a_wrong_path_is_explained_by_the_worker(three_files):
    """The message survives the way back from the other process."""
    dataset = Dataset.read_file(three_files[0])
    deferred = _named_op("analysis.stast")(dataset, False)
    with pytest.raises(AttributeError, match="Did you mean 'stats'"):
        deferred.compute(scheduler="processes")
