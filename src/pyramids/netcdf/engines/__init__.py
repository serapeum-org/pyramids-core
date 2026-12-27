"""Engines of :class:`pyramids.netcdf.NetCDFBase`.

Follows :mod:`pyramids.dataset.engines`: each engine owns one family of operations, reached
as `nc.interop`, `nc.variables` and `nc.selection`. `NetCDFBase` also offers some of them
directly, such as `nc.sel(...)`; `docs/reference/netcdf/public-api.md` says which.

Their names are **distinct** from those of the engines `NetCDFBase` inherits from `Dataset`
(`io`, `spatial`, …). They reuse :class:`pyramids.dataset.engines._base._Engine` for the
reference to the dataset and the pickle placeholder (#615).
"""
