"""Variables engine for :class:`~pyramids.netcdf.ugrid.dataset.MeshDataset` (``mesh.variables``).

Owns the data-variable family: the **read** half (a read-only mapping of ``{name: MeshVariable}``)
and the **editing** half -- ``with_variable`` / ``attach_data`` / ``rename_variable`` /
``drop_variables``.

The read half exists so that ``mesh.variables`` means what ``nc.variables`` means. The two classes
share no base class, but the mesh API is deliberately aligned with the NetCDF one, and this member
had drifted: ``mesh.variables["x"]`` raised ``TypeError: not subscriptable`` while
``nc.variables["x"]`` returned a variable, leaving ``data_vars`` as the mesh's only read mapping
(#1788). A UGRID derivation is immutable, so each of these returns a *new* dataset
rather than mutating in place: this engine builds the replacement ``{name: variable}`` mapping and
hands it to ``MeshDataset._rebuild``.

``attach_data`` delegates back to ``MeshDataset._attach_data_impl`` rather than moving its body
here: that body reads a results-only file through the module-level ``_require_existing_file`` /
``_resolve_attach_driver`` / ``_read_data_through_driver`` helpers in ``dataset.py``, which this
module cannot import without a cycle (``dataset`` imports this engine for its ``variables``
accessor). The engine method delegates to it, exactly as ``mesh.glyph.animate`` delegates to
``MeshDataset._animate_impl``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from pyramids.netcdf.ugrid.engines._base import _MeshEngine
from pyramids.netcdf.ugrid.models import MeshVariable

if TYPE_CHECKING:
    from pathlib import Path

    from pyramids.netcdf.ugrid.dataset import MeshDataset


class _MeshVariables(_MeshEngine, Mapping[str, MeshVariable]):
    """Data-variable read + edit for a mesh (``mesh.variables``).

    A read-only :class:`~collections.abc.Mapping` of ``{name: MeshVariable}`` that also carries
    the editing verbs: ``with_variable``, ``attach_data``, ``rename_variable``,
    ``drop_variables``. Reading never mutates, and each editing verb returns a *new* dataset.

    Subclassing `Mapping` rather than hand-writing the protocol means ``get``, ``keys``,
    ``items``, ``values`` and ``__contains__`` all derive from the three methods below, so they
    cannot drift from each other. The mapping reads **through** to the owning dataset, so a
    dataset derived by one of the editing verbs reports its own variables.

    Note:
        Subclassing `Mapping` changes four public behaviours, not one. Measured against the twin
        this mirrors, `NetCDFBase.variables`, to decide which are correct:

        - ``bool(mesh.variables)`` is now ``False`` for a mesh carrying no data variables, where
          it was unconditionally ``True``. Use ``mesh.variables is not None`` if you meant "does
          this mesh have the accessor".
        - ``hash(mesh.variables)`` now raises ``TypeError``. The twin is unhashable too, so this
          is alignment: an accessor is a handle onto a dataset, not a value to key a dict by.
        - ``reversed(mesh.variables)`` works. `Mapping` sets ``__reversed__ = None``, which would
          have made it raise while the twin reversed fine, so `__reversed__` is defined below to
          close that divergence.
        - ``==`` compares the mapping's contents instead of object identity. Two accessors onto
          equal contents now compare equal where they previously did not.

        The last one answers differently on the two classes, legitimately: `NetCDFBase`'s values
        are `Variable` (identity equality) and the mesh's are `MeshVariable` (a dataclass, field
        equality), so comparing against an equal-but-distinct mapping gives ``False`` there and
        ``True`` here. That difference belongs to the value types, not to this accessor.

    Examples:
        - Read a variable by name, the way ``nc.variables`` reads:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid import MeshDataset
            >>> mesh = MeshDataset.from_arrays(
            ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            ...     data={"depth": np.array([2.0, 4.0])},
            ... )
            >>> mesh.variables["depth"].data.tolist()
            [2.0, 4.0]
            >>> mesh.variables["depth"].location
            'face'

            ```
        - Iterate, size and test membership without touching the data:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid import MeshDataset
            >>> mesh = MeshDataset.from_arrays(
            ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            ...     data={"depth": np.array([2.0, 4.0]), "roughness": np.array([0.02, 0.03])},
            ... )
            >>> sorted(mesh.variables)
            ['depth', 'roughness']
            >>> len(mesh.variables)
            2
            >>> "depth" in mesh.variables
            True
            >>> list(reversed(mesh.variables))
            ['roughness', 'depth']

            ```
        - Edit and read through the same accessor -- editing returns a new dataset:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid import MeshDataset
            >>> mesh = MeshDataset.from_arrays(
            ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            ...     data={"depth": np.array([2.0, 4.0])},
            ... )
            >>> wider = mesh.variables.with_variable("silt", np.array([0.1, 0.2]))
            >>> sorted(wider.variables)
            ['depth', 'silt']
            >>> sorted(mesh.variables)
            ['depth']

            ```

    See Also:
        pyramids.netcdf.netcdf.NetCDFBase.variables: The rectangular twin this mirrors.
        pyramids.netcdf.ugrid.dataset.MeshDataset.data_vars: The deprecated xarray spelling.
    """

    __slots__ = ()

    def __getitem__(self, name: str) -> MeshVariable:
        """The variable called ``name``.

        Args:
            name: The variable name, as :attr:`MeshDataset.variable_names` spells it.

        Returns:
            MeshVariable: The variable.

        Raises:
            KeyError: No variable of that name -- a mapping's error, where this accessor
                previously raised ``TypeError`` for every subscript.
        """
        return self._ds._data_variables[name]

    def __iter__(self) -> Iterator[str]:
        """The variable names, in the order the dataset holds them.

        Returns:
            Iterator[str]: The names.
        """
        return iter(self._ds._data_variables)

    def __len__(self) -> int:
        """How many data variables the mesh carries.

        Returns:
            int: The count.
        """
        return len(self._ds._data_variables)

    def __reversed__(self) -> Iterator[str]:
        """The variable names, last first.

        `Mapping` sets ``__reversed__ = None``, which made this accessor non-reversible while
        the twin it mirrors, `NetCDFBase.variables`, reversed fine -- it is a `dict` subclass and
        `dict` has been reversible since Python 3.8. That was a divergence introduced by adopting
        the mixin, so it is closed here rather than inherited.

        Returns:
            Iterator[str]: The names in reverse insertion order.
        """
        return reversed(list(self._ds._data_variables))

    def get(self, key: str, default: Any = None) -> Any:
        """The variable called ``key``, or ``default`` when there is none.

        `Mapping` supplies this already; it is spelled out so the signature carries an ``Args:``
        block of its own, which the ugrid docstring-surface guard requires of every public
        callable on an engine.

        Args:
            key: The variable name.
            default: What to return when no variable has that name. Any type -- `Mapping`
                places no constraint on it, and narrowing it to `MeshVariable | None` made
                this signature incompatible with the supertype (mypy `override`).

        Returns:
            Any: The variable, else ``default``. Annotated bare rather than
                ``MeshVariable | Any``, which mypy collapses to ``Any`` anyway and which
                reads as if it narrowed something.

        Examples:
            - Fetch a variable that exists, then one that does not:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"depth": np.array([2.0, 4.0])},
                ... )
                >>> mesh.variables.get("depth").data.tolist()
                [2.0, 4.0]
                >>> mesh.variables.get("missing") is None
                True

                ```
            - Supply a fallback instead of ``None``:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"depth": np.array([2.0, 4.0])},
                ... )
                >>> mesh.variables.get("missing", "absent")
                'absent'

                ```
        """
        return self._ds._data_variables.get(key, default)

    def with_variable(
        self,
        name: str,
        data: np.ndarray,
        *,
        location: str = "face",
        nodata: float | None = None,
    ) -> MeshDataset:
        """Return a new dataset with ``name`` added or replaced.

        UGRID derivations are immutable — unlike ``NetCDFBase.set_variable`` this does not mutate
        in place but returns a fresh dataset. A 2-D ``data`` array is treated as temporal
        (leading axis = time); a 1-D array is a static per-element variable.

        Args:
            name: Variable name to add or replace.
            data: The values; ``(n_elements,)`` static or ``(n_time, n_elements)`` temporal.
            location: Mesh location — ``"face"``, ``"node"`` or ``"edge"``. Defaults to
                ``"face"``.
            nodata: Optional no-data value for the new variable.

        Returns:
            MeshDataset: A new dataset carrying the variable.
        """
        arr = np.asarray(data)
        variable = MeshVariable(
            name=name,
            location=location,
            mesh_name=self._ds.mesh_name,
            shape=arr.shape,
            nodata=nodata,
            _data=arr,
        )
        new_vars = dict(self._ds._data_variables)
        new_vars[name] = variable
        return self._ds._rebuild(new_vars)

    def attach_data(
        self, path: str | Path, driver: str | None = None, lazy: bool = True
    ) -> MeshDataset:
        """Attach a results-only file's variables to this mesh.

        Some formats carry values but no topology — an SMS ``.dat``, an XMDF, an XDMF — and must
        be paired with a mesh read from elsewhere. Those drivers declare ``needs_mesh``, and
        :meth:`read_file` refuses them, pointing here.

            >>> mesh = MeshDataset.read_file("domain.2dm")       # doctest: +SKIP
            >>> result = mesh.variables.attach_data("velocity.dat")  # doctest: +SKIP

        The driver returns **only the variables it read**; this method merges them onto the
        dataset. That division is deliberate — it makes a name the dataset already defines an
        unambiguous collision, and means a driver cannot drop the dataset's own variables by
        rebuilding the mapping.

        The driver checks the file's declared element count against this mesh. That check is the
        only safeguard there is: a bare results file carries nothing identifying the mesh it
        belongs to, so attaching it to the wrong one would otherwise produce a plausible and
        entirely wrong dataset.

        Delegates to :meth:`~pyramids.netcdf.ugrid.dataset.MeshDataset._attach_data_impl`: the
        body reads the file through module-level helpers in ``dataset.py`` that this engine
        cannot import without a cycle.

        Args:
            path: The results file to read.
            driver: Name of a registered driver to use, bypassing detection. ``None`` (the
                default) picks the ``needs_mesh`` driver claiming the file's suffix.
            lazy: Defer reading variable values until first access. Defaults to True.

        Returns:
            A new dataset carrying this mesh plus the attached variables. This dataset is
            unchanged.

        Raises:
            FileNotFoundError: If the results file does not exist.
            DriverNotExistError: If ``driver`` names a driver that is not installed.
            UnsupportedMeshFormatError: If no installed driver can attach this file, the
                named driver does not declare ``needs_mesh``, or the driver returned
                something other than a mapping of name to :class:`MeshVariable`.
            ValueError: If the driver returns a variable whose name this dataset already
                uses, or reports an element-count mismatch against this mesh.
        """
        return self._ds._attach_data_impl(path, driver, lazy)

    def drop_variables(self, names: str | list[str]) -> MeshDataset:
        """Return a new dataset without the named variable(s).

        Args:
            names: A variable name, or a list of them, to drop.

        Returns:
            MeshDataset: A new dataset without those variables.

        Raises:
            KeyError: A named variable is not present.
        """
        drop = [names] if isinstance(names, str) else list(names)
        new_vars = dict(self._ds._data_variables)
        for name in drop:
            if name not in new_vars:
                raise KeyError(
                    f"Variable {name!r} not found. Available: {self._ds.variable_names}"
                )
            del new_vars[name]
        return self._ds._rebuild(new_vars)

    def rename_variable(self, old: str, new: str) -> MeshDataset:
        """Return a new dataset with variable ``old`` renamed to ``new``.

        Args:
            old: The current variable name.
            new: The new name.

        Returns:
            MeshDataset: A new dataset with the variable renamed.

        Raises:
            KeyError: ``old`` is not present.
            ValueError: ``new`` already names a different variable.
        """
        if old not in self._ds._data_variables:
            raise KeyError(
                f"Variable {old!r} not found. Available: {self._ds.variable_names}"
            )
        if new in self._ds._data_variables and new != old:
            raise ValueError(f"Variable {new!r} already exists.")
        new_vars: dict[str, MeshVariable] = {}
        for name, var in self._ds._data_variables.items():
            if name == old:
                # `replace` keeps the lazy loader and every other field, only re-labelling
                # the variable, so a rename never forces a read.
                new_vars[new] = replace(var, name=new)
            else:
                new_vars[name] = var
        return self._ds._rebuild(new_vars)
