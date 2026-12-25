"""Unit tests for :mod:`pyramids.processing.schema`."""

import pytest

from pyramids.processing.schema import Parameter, ToolMetadata, validate_parameters


class TestParameter:
    """Tests for the Parameter dataclass."""

    def test_init_invalid_parameter_type_raises(self):
        """An unknown parameter_type is rejected at construction.

        Test scenario:
            Building a Parameter with a type outside PARAMETER_TYPES raises ValueError
            naming the offending type.
        """
        with pytest.raises(ValueError, match="unknown parameter_type") as exc:
            Parameter("x", "Nonsense")
        assert "Nonsense" in str(exc.value), (
            f"message should name the type: {exc.value}"
        )

    def test_init_choices_on_non_optionlist_raises(self):
        """choices are only valid for an OptionList parameter.

        Test scenario:
            Passing choices for a String param raises ValueError.
        """
        with pytest.raises(ValueError, match="OptionList"):
            Parameter("x", "String", choices=("a", "b"))

    @pytest.mark.parametrize(
        "parameter_type, expected",
        [
            ("Float", True),
            ("Integer", True),
            ("Boolean", True),
            ("String", True),
            ("Field", True),
            ("OptionList", True),
            ("NewFile", True),
            ("Raster", False),
            ("Vector", False),
        ],
    )
    def test_is_serializable_derived(self, parameter_type, expected):
        """is_serializable is derived from parameter_type when not overridden.

        Args:
            parameter_type: The tagged parameter type.
            expected: Whether a value of that type is serializable.

        Test scenario:
            Scalar/file types serialize; in-memory Raster/Vector do not.
        """
        spec = Parameter(
            "x",
            parameter_type,
            choices=("a",) if parameter_type == "OptionList" else None,
        )
        assert spec.is_serializable is expected, (
            f"{parameter_type} serializable should be {expected}"
        )

    def test_is_serializable_override(self):
        """An explicit serializable flag overrides the derived value.

        Test scenario:
            A Raster param marked serializable=True reports True.
        """
        spec = Parameter("x", "Raster", serializable=True)
        assert spec.is_serializable is True, "explicit override should win"

    @pytest.mark.parametrize("value", [0, 3, -2, 2.5, -1.0])
    def test_validate_float_accepts_numbers(self, value):
        """Float accepts ints and floats.

        Args:
            value: A numeric value.

        Test scenario:
            int and float values pass Float validation.
        """
        Parameter("x", "Float").validate(value)

    @pytest.mark.parametrize("value", [True, "1.0", [1.0], None, {"a": 1}])
    def test_validate_float_rejects_non_numbers(self, value):
        """Float rejects bools, strings, arrays, None, dicts.

        Args:
            value: A non-numeric value (bool is explicitly excluded).

        Test scenario:
            Passing a numpy-array-like / callable / bool to a Float param raises.
        """
        spec = Parameter("x", "Float")
        with pytest.raises(ValueError, match="expects Float"):
            spec.validate(value)

    def test_validate_integer_rejects_bool_and_float(self):
        """Integer rejects bool and float.

        Test scenario:
            True and 1.5 both fail Integer validation.
        """
        spec = Parameter("x", "Integer")
        with pytest.raises(ValueError):
            spec.validate(True)
        with pytest.raises(ValueError):
            spec.validate(1.5)

    def test_validate_boolean(self):
        """Boolean accepts only bool.

        Test scenario:
            True passes; 1 (int) fails.
        """
        spec = Parameter("x", "Boolean")
        spec.validate(True)
        with pytest.raises(ValueError):
            spec.validate(1)

    @pytest.mark.parametrize("parameter_type", ["String", "Field"])
    def test_validate_string_like(self, parameter_type):
        """String and Field accept str and reject non-str.

        Args:
            parameter_type: String or Field.

        Test scenario:
            "elevation" passes; 3 fails.
        """
        spec = Parameter("x", parameter_type)
        spec.validate("elevation")
        with pytest.raises(ValueError):
            spec.validate(3)

    def test_integer_choices_are_enforced(self):
        """Integer choices bind in validate, in coerce and in the help text.

        Test scenario:
            4 is a declared choice and passes both paths; 5 is an integer but not a
            choice, so both reject it.
        """
        spec = Parameter("connectedness", "Integer", 4, choices=(4, 8))
        spec.validate(4)
        assert spec.coerce("8") == 8
        with pytest.raises(ValueError, match=r"one of \[4, 8\]"):
            spec.validate(5)
        with pytest.raises(ValueError, match=r"not in \[4, 8\]"):
            spec.coerce("5")
        assert "Integer [4, 8]" in spec.help(), spec.help()

    def test_validate_optionlist_enforces_choices(self):
        """OptionList enforces membership in choices.

        Test scenario:
            An allowed value passes; a disallowed one raises with the allowed set.
        """
        spec = Parameter("x", "OptionList", choices=("degrees", "radians"))
        spec.validate("radians")
        with pytest.raises(ValueError, match=r"one of \['degrees', 'radians'\]"):
            spec.validate("percent")

    def test_validate_newfile_accepts_path(self, tmp_path):
        """NewFile accepts str and os.PathLike.

        Args:
            tmp_path: pytest temp path fixture (an os.PathLike).

        Test scenario:
            Both a string path and a Path object validate.
        """
        spec = Parameter("out", "NewFile")
        spec.validate("out.tif")
        spec.validate(tmp_path / "out.tif")

    @pytest.mark.parametrize("value", [3857, "EPSG:4326", object()])
    def test_validate_crs_accepts_any_form(self, value):
        """A CRS parameter accepts an EPSG code, a string, or an opaque object.

        Args:
            value: a CRS form the engine's ``sr_from_user_input`` would accept.

        Test scenario:
            An int code, an authority string, and a stand-in pyproj/osr object all
            pass schema validation (a malformed value is left for the engine).
        """
        Parameter("crs", "CRS").validate(value)

    @pytest.mark.parametrize("value", [None, True, False])
    def test_validate_crs_rejects_none_and_bool(self, value):
        """A CRS parameter rejects ``None`` and booleans.

        Args:
            value: a value that is categorically not a CRS.

        Test scenario:
            ``None`` and either boolean raise ValueError naming the parameter.
        """
        with pytest.raises(ValueError, match="expects CRS"):
            Parameter("crs", "CRS").validate(value)

    @pytest.mark.parametrize(
        "parameter_type, value, expected",
        [
            ("CRS", 3857, True),
            ("CRS", "EPSG:4326", True),
            ("CRS", object(), False),
            ("CRS", True, False),
            ("Float", 2.5, True),
            ("Raster", "r.tif", False),
        ],
    )
    def test_is_value_serializable(self, parameter_type, value, expected):
        """``is_value_serializable`` is value-based for CRS and type-based otherwise.

        Args:
            parameter_type: the parameter's declared type.
            value: the value being judged.
            expected: whether it can be written to a pipeline file.

        Test scenario:
            A CRS int/str is serializable while an opaque object (or a bool) is not;
            a non-CRS parameter falls back to its type-level ``is_serializable``.
        """
        param = Parameter("p", parameter_type)
        result = param.is_value_serializable(value)
        assert result is expected, (
            f"{parameter_type}/{value!r}: expected {expected}, got {result}"
        )

    @pytest.mark.parametrize(
        "parameter_type, raw, expected",
        [
            ("Float", "2.5", 2.5),
            ("Integer", "3", 3),
            ("Boolean", "true", True),
            ("Boolean", "off", False),
            ("String", "hello", "hello"),
        ],
    )
    def test_coerce_valid(self, parameter_type, raw, expected):
        """coerce converts a CLI string to the parameter's type.

        Args:
            parameter_type: The tagged type.
            raw: The raw CLI string.
            expected: The coerced value.

        Test scenario:
            Numeric/boolean/string coercions produce the right Python value.
        """
        result = Parameter("x", parameter_type).coerce(raw)
        assert result == expected, (
            f"coerce({raw!r}) -> {result!r}, expected {expected!r}"
        )

    def test_coerce_boolean_invalid_raises(self):
        """coerce rejects an unparseable boolean string.

        Test scenario:
            "maybe" is not a boolean and raises ValueError.
        """
        spec = Parameter("x", "Boolean")
        with pytest.raises(ValueError, match="not a boolean"):
            spec.coerce("maybe")

    def test_coerce_optionlist_invalid_raises(self):
        """coerce rejects a value outside an OptionList's choices.

        Test scenario:
            "percent" is not among the allowed choices and raises.
        """
        spec = Parameter("x", "OptionList", choices=("degrees",))
        with pytest.raises(ValueError, match="not in"):
            spec.coerce("percent")

    @pytest.mark.parametrize("parameter_type", ["Float", "Integer"])
    def test_coerce_numeric_invalid_raises(self, parameter_type):
        """coerce raises on a non-numeric string for Float/Integer.

        Args:
            parameter_type: the numeric parameter type under test.

        Test scenario:
            "abc" cannot be parsed by float()/int() and raises ValueError.
        """
        spec = Parameter("x", parameter_type)
        with pytest.raises(ValueError):
            spec.coerce("abc")

    def test_help_contains_name_type_and_flag(self):
        """help renders name, type, optionality, default, and description.

        Test scenario:
            A required Field param's help mentions the name, type, and 'required'.
        """
        text = Parameter(
            "column", "Field", optional=False, description="Numeric column."
        ).help()
        assert "column" in text, text
        assert "Field" in text, text
        assert "required" in text, text


class TestToolMetadata:
    """Tests for the ToolMetadata dataclass."""

    def test_init_invalid_input_type_raises(self):
        """An invalid input type is rejected.

        Test scenario:
            input_type='Blah' raises ValueError listing valid input types.
        """
        with pytest.raises(ValueError, match="input_type must be one of"):
            ToolMetadata("t", "Blah", "Dataset")

    def test_init_invalid_output_type_raises(self):
        """An invalid output_type is rejected.

        Test scenario:
            output_type='Blah' raises ValueError.
        """
        with pytest.raises(ValueError, match="output_type must be one of"):
            ToolMetadata("t", "Dataset", "Blah")

    def test_init_duplicate_param_names_raises(self):
        """Duplicate parameter names are rejected.

        Test scenario:
            Two parameters both named 'band' raise ValueError.
        """
        dup = (Parameter("band", "Integer"), Parameter("band", "Integer"))
        with pytest.raises(ValueError, match="duplicate parameter names"):
            ToolMetadata("t", "Dataset", "Dataset", dup)

    def test_method_name_defaults_to_name(self):
        """method_name falls back to the tool name.

        Test scenario:
            With no explicit method, method_name equals name; with one, it wins.
        """
        assert ToolMetadata("slope", "Dataset", "Dataset").method_name == "slope"
        assert (
            ToolMetadata("s", "Dataset", "Dataset", method="do_slope").method_name
            == "do_slope"
        )

    def test_param_lookup(self):
        """param returns the matching Parameter or None.

        Test scenario:
            A known param is found; an unknown one returns None.
        """
        spec = ToolMetadata(
            "slope", "Dataset", "Dataset", (Parameter("band", "Integer"),)
        )
        assert spec.param("band") is not None, "known param should be found"
        assert spec.param("nope") is None, "unknown param should be None"

    def test_help_lists_params(self):
        """help renders the header and each parameter.

        Test scenario:
            A tool with one param renders its input_type -> output_type header and the param.
        """
        spec = ToolMetadata(
            "slope", "Dataset", "Dataset", (Parameter("band", "Integer"),), "Slope."
        )
        text = spec.help()
        assert "Dataset -> Dataset" in text, text
        assert "band" in text, text

    def test_help_no_params(self):
        """help states '(none)' when a tool has no parameters.

        Test scenario:
            A parameterless tool's help mentions '(none)'.
        """
        assert "(none)" in ToolMetadata("t", "Dataset", "Dataset").help()

    def test_init_deprecated_for_unknown_raises(self):
        """A deprecated alias must point at a declared parameter.

        Test scenario:
            Declaring an alias whose ``deprecated_for`` names no sibling parameter
            raises ValueError at construction, naming both.
        """
        with pytest.raises(ValueError, match="deprecated alias"):
            ToolMetadata(
                "t",
                "Dataset",
                "Dataset",
                (Parameter("old", "Integer", deprecated_for="nope"),),
            )

    def test_normalize_parameters_translates_alias(self):
        """A deprecated alias is renamed to its canonical parameter.

        Test scenario:
            A spec spelling the alias comes back spelled canonically, and the
            translated alias Parameter is reported for the caller to warn on.
        """
        tool = ToolMetadata(
            "t",
            "Dataset",
            "Dataset",
            (
                Parameter("crs", "CRS", optional=False),
                Parameter("to_epsg", "CRS", deprecated_for="crs"),
            ),
        )
        normalized, applied = tool.normalize_parameters({"to_epsg": 3857})
        assert normalized == {"crs": 3857}, normalized
        assert [p.name for p in applied] == ["to_epsg"], applied

    def test_normalize_parameters_no_alias_is_noop(self):
        """A spec already spelled canonically is returned unchanged.

        Test scenario:
            With only the canonical name present, nothing is translated and no
            alias is reported.
        """
        tool = ToolMetadata(
            "t",
            "Dataset",
            "Dataset",
            (
                Parameter("crs", "CRS", optional=False),
                Parameter("to_epsg", "CRS", deprecated_for="crs"),
            ),
        )
        normalized, applied = tool.normalize_parameters({"crs": 3857})
        assert normalized == {"crs": 3857}, normalized
        assert applied == [], applied

    def test_normalize_parameters_both_raises(self):
        """Supplying both the alias and the canonical name is rejected.

        Test scenario:
            ``{"crs": .., "to_epsg": ..}`` raises ValueError naming both spellings.
        """
        tool = ToolMetadata(
            "t",
            "Dataset",
            "Dataset",
            (
                Parameter("crs", "CRS", optional=False),
                Parameter("to_epsg", "CRS", deprecated_for="crs"),
            ),
        )
        with pytest.raises(ValueError, match="either 'crs' or its deprecated alias"):
            tool.normalize_parameters({"crs": 3857, "to_epsg": 3857})


class TestValidateParametersAliasAware:
    """``validate_parameters`` treats a deprecated alias as satisfying its canonical."""

    @staticmethod
    def _tool() -> ToolMetadata:
        """A tool with a required ``crs`` and its deprecated ``to_epsg`` alias."""
        return ToolMetadata(
            "t",
            "Dataset",
            "Dataset",
            (
                Parameter("crs", "CRS", optional=False),
                Parameter("to_epsg", "CRS", deprecated_for="crs"),
            ),
        )

    def test_alias_satisfies_required_canonical(self):
        """Spelling only the deprecated alias satisfies the required canonical param.

        Test scenario:
            ``{"to_epsg": 3857}`` validates even though ``crs`` is absent, because
            the alias points at it.
        """
        validate_parameters(self._tool(), {"to_epsg": 3857})

    def test_missing_when_neither_alias_nor_canonical(self):
        """An empty spec still reports the required canonical parameter as missing.

        Test scenario:
            ``{}`` raises ValueError naming ``crs`` as the missing required param.
        """
        with pytest.raises(ValueError, match="missing required parameter.*crs"):
            validate_parameters(self._tool(), {})

    def test_for_serialization_rejects_opaque_crs(self):
        """A CRS object is rejected under ``for_serialization`` but an int is not.

        Test scenario:
            ``{"crs": 3857}`` serializes; ``{"crs": object()}`` raises the
            not-pipeline-serializable error.
        """
        tool = self._tool()
        validate_parameters(tool, {"crs": 3857}, for_serialization=True)
        with pytest.raises(
            ValueError, match="not\n?.*serializable|not pipeline-serializable"
        ):
            validate_parameters(tool, {"crs": object()}, for_serialization=True)
