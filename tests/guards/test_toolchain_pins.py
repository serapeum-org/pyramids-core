"""Guard the integrity verification of the toolchain binaries the wheel build downloads and executes.

The macOS and Windows wheels take their native stack from conda-forge, which means the build first
downloads two third-party binaries off the network and runs them: `pixi` (both
`ci/setup-gdal-from-pixi.{sh,ps1}`) and, on the osx-64 cross-compile only, `micromamba`
(`ci/setup-gdal-micromamba.sh`). Until #1553 neither fetch was integrity-checked -- pixi was pinned by
its `v<version>` release tag alone, and micromamba arrived as `curl ... | tar -xj`, whose bytes never
landed on disk where a digest could be taken at all. A GitHub release asset is mutable: it can be
deleted and re-uploaded under the same tag with different bytes, so a tag pins which release is pulled
and only a digest pins what gets executed.

These are assertions over the scripts and the workflow rather than a test suite, because the change
they protect is CI configuration with no importable unit. The load-bearing one is
`TestAVersionBumpForcesTheVerificationMaterialToBeRefreshed`: the digests live in per-version tables, so
bumping `PIXI_VERSION` or `MICROMAMBA_VERSION` without adding the matching digests would leave the
scripts failing closed at build time -- these tests surface that in the unit suite instead, where it
costs seconds rather than a 30-minute macOS leg.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

# Pure text/YAML inspection of committed files -- no osgeo, no built wheel -- so this belongs in the
# `core` selection alongside the other CI-wiring guards.
pytestmark = pytest.mark.core

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PIXI_SH = _REPO_ROOT / "ci" / "setup-gdal-from-pixi.sh"
_PIXI_PS1 = _REPO_ROOT / "ci" / "setup-gdal-from-pixi.ps1"
_VCPKG_PS1 = _REPO_ROOT / "ci" / "setup-gdal-from-vcpkg.ps1"
_MAMBA_SH = _REPO_ROOT / "ci" / "setup-gdal-micromamba.sh"
_WHEEL_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "bundle-pypi-wheels.yml"
_ICU_PIN_CHECK = _REPO_ROOT / ".github" / "workflows" / "icu-pin-check.yml"

# Each of these is spawned as `powershell -File` by a cibuildwheel Windows before-all --
# the pixi one from `[tool.cibuildwheel.windows]`, the vcpkg one from the
# `CIBW_BEFORE_ALL_WINDOWS` override in `build-winarm64-wheels`. They run in separate jobs
# on separate runners, so they do not share a child; what they share is the hazard, a
# PowerShell 5.1 child whose PSModulePath was inherited from pwsh 7.
_WINDOWS_BEFORE_ALL_PS1 = (_PIXI_PS1, _VCPKG_PS1)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _executable_code(path: Path) -> str:
    """Return a script's code with comment lines dropped, as one space-joined string.

    The shadowing guard has to read executable code only: the scripts *name* both banned
    commands in the comments explaining why they must not call them.
    """
    return " ".join(
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )


def _workflow_env(path: Path) -> dict:
    """Return a workflow's top-level `env:` block."""
    return yaml.safe_load(path.read_text(encoding="utf-8")).get("env", {}) or {}


def _pinned_versions() -> tuple[str, str]:
    """Return the `(PIXI_VERSION, MICROMAMBA_VERSION)` the wheel build pins."""
    env = _workflow_env(_WHEEL_WORKFLOW)
    return str(env["PIXI_VERSION"]), str(env["MICROMAMBA_VERSION"])


def _sh_case_table(text: str, func: str) -> dict[str, str]:
    """Return the `<key> -> <digest>` map of a `_name() { case ... esac }` helper in a shell script.

    The scripts spell their pins as a `case` on `"<version>/<asset>"` returning the digest via `echo`,
    matching the existing `_icu_sha256()` idiom in `ci/build-icu-min-data.sh`.
    """
    body = re.search(rf"^{func}\(\)\s*\{{(.*?)^\}}", text, re.S | re.M)
    assert body, (
        f"{func}() not found -- the pin table it holds is what these guards check"
    )
    pairs = re.findall(
        r'^\s*([^\s()|*]+)\)\s*(?:\n\s*)?echo\s+"([^"]*)"', body.group(1), re.M
    )
    return {key: value for key, value in pairs if value}


def _ps1_hashtable(text: str, name: str) -> dict[str, str]:
    """Return the `<key> -> <digest>` map of a `$Name = @{ "k" = "v" }` PowerShell hashtable."""
    body = re.search(rf"\${name}\s*=\s*@\{{(.*?)\}}", text, re.S)
    assert body, (
        f"${name} not found -- the pin table it holds is what these guards check"
    )
    return dict(re.findall(r'"([^"]+)"\s*=\s*"([^"]+)"', body.group(1)))


def _micromamba_platforms() -> set[str]:
    """Return every `HOST_PLATFORM` the micromamba script can resolve, read from its own `case`."""
    text = _MAMBA_SH.read_text(encoding="utf-8")
    return set(re.findall(r'HOST_PLATFORM="([a-z0-9-]+)"\s*;;', text))


class TestEveryDownloadedBinaryIsVerifiedBeforeItRuns:
    """A downloaded binary executed without a digest check is the defect #1553 names."""

    @pytest.mark.parametrize(
        ("path", "needle"),
        [
            (_PIXI_SH, "expected_sha"),
            (_PIXI_PS1, "ExpectedSha"),
            (_MAMBA_SH, "MAMBA_SHA"),
        ],
        ids=["pixi-sh", "pixi-ps1", "micromamba-sh"],
    )
    def test_the_script_compares_a_digest(self, path: Path, needle: str):
        """Each script must hold the fetched bytes against a pinned digest."""
        text = path.read_text(encoding="utf-8")

        assert needle in text, (
            f"{path.name} no longer compares a pinned digest ({needle} is gone): it downloads a "
            f"third-party binary and executes it, which is exactly the gap #1553 closed"
        )
        assert re.search(
            r"sha256sum|shasum -a 256|Security\.Cryptography\.SHA256", text
        ), (
            f"{path.name} has no SHA256 primitive, so nothing can be verifying the download"
        )

    @pytest.mark.parametrize("path", _WINDOWS_BEFORE_ALL_PS1, ids=lambda p: p.stem)
    @pytest.mark.parametrize(
        "banned", ["Get-FileHash", "Expand-Archive"], ids=["hash", "unzip"]
    )
    def test_no_windows_before_all_uses_a_module_the_51_child_cannot(
        self, path: Path, banned: str
    ):
        """Two commands are unusable in the PowerShell 5.1 child the wheel build spawns.

        Test scenario:
            bundle-pypi-wheels.yml runs its steps in pwsh 7, and cibuildwheel's before-all
            invokes `powershell -File ci/setup-gdal-from-*.ps1` -- Windows PowerShell 5.1
            -- which inherits pwsh's `PSModulePath`, where PowerShell 7's module root
            precedes Windows PowerShell's. Most commands survive that: `Write-Host`,
            `Test-Path` and `Add-Type` resolve as compiled `Cmdlet`s out of the 5.1
            engine's own path, so the shadowing manifest is irrelevant to them. Two do
            not survive, each in its own way:

            - `Get-FileHash` does not resolve at all -- "The term 'Get-FileHash' is not
              recognized" (run 47617237654, the 0.86.0 release).
            - `Expand-Archive` resolves, because PowerShell 7 ships it as a **script
              function**, and then fails inside itself: that function calls
              `ZipFile::ExtractToDirectory(source, destination, <bool overwrite>)`, and
              .NET Framework 4.x -- which 5.1 runs on -- has no overload taking a bool
              there. Its only 3-argument form takes a `System.Text.Encoding`, so the bool
              does not bind and the call is reported as having no 3-argument overload at
              all: "Cannot find an overload for ExtractToDirectory and the argument
              count: 3" (run 47658099772).

            The second one is why `Get-Command` is not a sufficient check: it reports
            `Expand-Archive` as present. `CommandType` does not settle it either -- both
            banned commands report `Function` even on a healthy 5.1, so `Function` does
            not imply broken. The discriminator is where the command resolves from,
            `(Get-Command x).Module.ModuleBase`: resolved under PowerShell 7's module
            root it is the 7 implementation running on a 5.1 engine and is suspect;
            resolved under Windows PowerShell 5.1's own module root it is safe.

            The hazard belongs to the 5.1 child, not to one script, so this runs over
            every `.ps1` cibuildwheel spawns as a Windows before-all. Only the pixi
            script has ever called either command; `setup-gdal-from-vcpkg.ps1` is covered
            so that it cannot start. Neither job runs on `pull_request`, which is why
            this guard is the only PR-time check on both.
        """
        assert banned not in _executable_code(path), (
            f"ci/{path.name} calls {banned}, which the PowerShell 5.1 child that "
            "cibuildwheel's before-all spawns from pwsh 7 cannot use -- the inherited "
            "PSModulePath puts PowerShell 7's modules first. Use the .NET equivalent "
            "instead, which needs no module lookup: "
            "[System.Security.Cryptography.SHA256] to hash, "
            "[System.IO.Compression.ZipFile]::ExtractToDirectory to unzip."
        )

    @pytest.mark.parametrize(
        ("operation", "replacement"),
        [
            ("hash", "Security.Cryptography.SHA256"),
            ("unzip", "Compression.ZipFile"),
        ],
    )
    def test_the_pixi_script_keeps_the_dotnet_replacements(
        self, operation: str, replacement: str
    ):
        """The pixi script hashes and unzips through .NET, the only forms 5.1 can use.

        Test scenario:
            Scoped to the pixi script because it is the only Windows before-all that
            hashes and unzips at all -- setup-gdal-from-vcpkg.ps1 stages a vcpkg tree and
            does neither, so requiring these calls of it would assert a contract it has
            no reason to meet. The ban above covers both scripts; this pins what the pixi
            one must use in place of the banned commands, so a revert cannot pass by
            simply deleting the verification.
        """
        assert replacement in _executable_code(_PIXI_PS1), (
            f"ci/setup-gdal-from-pixi.ps1 must {operation} via {replacement}, the only "
            "form of that operation available to the PowerShell 5.1 child the wheel "
            "build spawns"
        )

    def test_the_pixi_script_keeps_what_the_dotnet_unzip_itself_depends_on(self):
        """The .NET unzip needs two things 5.1 cannot supply by default; pin both.

        Test scenario:
            `[System.IO.Compression.ZipFile]` being named is not sufficient on its own --
            the replacement only works on the 5.1 child because of two further details,
            and neither is implied by the class name the test above pins:

            - `Add-Type -AssemblyName System.IO.Compression.FileSystem` is required on
              5.1, where that assembly is not loaded by default. It is a no-op on
              PowerShell 7 and carries `-ErrorAction SilentlyContinue`, so it reads as a
              removable line to anyone tidying the script on a 7 host -- deleting it
              restores a 5.1-only break of exactly the class that cost the 0.86.0 release
              two runs, and every other test here would still pass.
            - The call must pass exactly two arguments. Only the 2-argument overload has
              the same signature on both runtimes: .NET Core adds a third `bool
              overwriteFiles` parameter that .NET Framework 4.x -- which 5.1 runs on --
              does not have (its own 3-argument form takes a `System.Text.Encoding`
              instead), and passing that flag is exactly how `Expand-Archive` failed from
              inside itself, so writing the same call directly reintroduces the defect.

            Comma-counting the call text assumes the arguments stay comma-free, which the
            current `($ArchivePath, $UnpackDir)` is; a future argument containing a comma
            would need this widened rather than deleted.
        """
        code = _executable_code(_PIXI_PS1)

        assert "Add-Type -AssemblyName System.IO.Compression.FileSystem" in code, (
            "ci/setup-gdal-from-pixi.ps1 must Add-Type "
            "System.IO.Compression.FileSystem before using [ZipFile]: the assembly is "
            "not loaded by default on the PowerShell 5.1 child the wheel build spawns, "
            "and the line is a harmless no-op on 7 rather than dead code"
        )

        call = re.search(r"ZipFile\]::ExtractToDirectory\(([^)]*)\)", code)
        assert call is not None, (
            "ci/setup-gdal-from-pixi.ps1 no longer calls "
            "[System.IO.Compression.ZipFile]::ExtractToDirectory(...) in executable code"
        )
        argument_count = len(call.group(1).split(","))
        assert argument_count == 2, (
            f"ExtractToDirectory is called with {argument_count} arguments "
            f"({call.group(1).strip()!r}); the 2-argument overload is the only one with "
            "the same signature on the .NET Framework 4.x that the PowerShell 5.1 child "
            "runs on, which has no overwrite-flag overload. Extract into a fresh "
            "directory and move the result instead of passing an overwrite flag"
        )

    def test_micromamba_does_not_pipe_a_download_into_tar(self):
        """`curl ... | tar` cannot be verified -- the bytes never land on disk.

        Test scenario:
            The pipe this guards against was written across a `\\` line continuation, so the `curl`
            and the `| tar` sat on different physical lines. Collapse the continuations first and
            match the logical line, or the very shape being banned slips through.
        """
        text = _MAMBA_SH.read_text(encoding="utf-8")
        logical = re.sub(r"\\\s*\n\s*", " ", text)
        piped = re.search(r"curl[^\n|]*\|\s*tar", logical)

        assert not piped, (
            "ci/setup-gdal-micromamba.sh pipes a download straight into tar again. The bytes never "
            "reach disk, so no digest can be taken before the binary runs (#1553)"
        )

    def test_pixi_fetches_the_archive_upstream_publishes_a_digest_for(self):
        """Upstream ships a sha256 for the archives only, never for the bare `pixi-<target>` asset."""
        assets = [
            *_sh_case_table(_PIXI_SH.read_text(encoding="utf-8"), "_pixi_sha256"),
            *_ps1_hashtable(_PIXI_PS1.read_text(encoding="utf-8"), "PixiSha256"),
        ]
        bare = [key for key in assets if not key.endswith((".tar.gz", ".zip"))]

        assert assets, "expected pinned pixi assets"
        assert not bare, (
            f"these pinned pixi assets are not archives: {bare}. prefix-dev/pixi publishes a sha256 "
            f"for pixi-<target>.tar.gz/.zip but none for the bare binary, so a bare asset cannot be "
            f"checked against an upstream digest (#1553)"
        )


class TestAVersionBumpForcesTheVerificationMaterialToBeRefreshed:
    """#1553's acceptance criterion: the pin tables must cover the version actually pinned."""

    def test_the_pinned_pixi_version_has_a_digest_on_both_platforms(self):
        """Both macOS arches and Windows resolve a digest for the pinned `PIXI_VERSION`."""
        pixi_version, _ = _pinned_versions()
        sh_keys = _sh_case_table(_PIXI_SH.read_text(encoding="utf-8"), "_pixi_sha256")
        ps1_keys = _ps1_hashtable(_PIXI_PS1.read_text(encoding="utf-8"), "PixiSha256")
        expected = {
            f"{pixi_version}/pixi-aarch64-apple-darwin.tar.gz": sh_keys,
            f"{pixi_version}/pixi-x86_64-apple-darwin.tar.gz": sh_keys,
            f"{pixi_version}/pixi-x86_64-pc-windows-msvc.zip": ps1_keys,
        }
        missing = [key for key, table in expected.items() if key not in table]

        assert not missing, (
            f"PIXI_VERSION is {pixi_version} in bundle-pypi-wheels.yml but these pins are missing: "
            f"{missing}. The scripts fail closed on a missing digest, so every macOS and Windows "
            f"wheel leg would die at before-all; add the digests from that release's sha256.sum"
        )

    def test_the_pinned_micromamba_version_has_a_tag_and_every_platform_digest(self):
        """The release tag carries a build suffix, so it is pinned per version too."""
        _, mamba_version = _pinned_versions()
        text = _MAMBA_SH.read_text(encoding="utf-8")
        tags = _sh_case_table(text, "_micromamba_release_tag")
        digests = _sh_case_table(text, "_micromamba_sha256")
        missing = [
            f"{mamba_version}/{platform}"
            for platform in sorted(_micromamba_platforms())
            if f"{mamba_version}/{platform}" not in digests
        ]

        assert mamba_version in tags, (
            f"MICROMAMBA_VERSION is {mamba_version} but _micromamba_release_tag() has no entry for "
            f"it. The tag is not derivable from the version (2.6.1 -> '2.6.1-0', 2.6.2 -> '2.6.2-1')"
        )
        assert not missing, (
            f"these micromamba platform digests are missing for {mamba_version}: {missing}. The "
            f"script resolves HOST_PLATFORM to each of {sorted(_micromamba_platforms())}, so a "
            f"platform without a digest fails closed on that host"
        )

    def test_every_pinned_digest_is_a_wellformed_sha256(self):
        """A truncated or upper-case digest would never match and fail the build closed."""
        tables = {
            "_pixi_sha256": _sh_case_table(
                _PIXI_SH.read_text(encoding="utf-8"), "_pixi_sha256"
            ),
            "$PixiSha256": _ps1_hashtable(
                _PIXI_PS1.read_text(encoding="utf-8"), "PixiSha256"
            ),
            "_micromamba_sha256": _sh_case_table(
                _MAMBA_SH.read_text(encoding="utf-8"), "_micromamba_sha256"
            ),
        }
        malformed = [
            f"{name}[{key}]={value!r}"
            for name, table in tables.items()
            for key, value in table.items()
            if not _SHA256.match(value)
        ]

        assert not malformed, (
            f"these pins are not 64 lower-case hex characters: {malformed}. The scripts compare the "
            f"digest as a string, so a malformed pin can only ever mismatch"
        )

    def test_icu_pin_check_still_mirrors_the_wheel_workflow_versions(self):
        """`icu-pin-check.yml` duplicates both pins to reproduce the real build; drift makes it lie."""
        wheel_env = _workflow_env(_WHEEL_WORKFLOW)
        icu_env = _workflow_env(_ICU_PIN_CHECK)
        drifted = {
            key: (str(wheel_env[key]), str(icu_env.get(key)))
            for key in ("PIXI_VERSION", "MICROMAMBA_VERSION")
            if str(wheel_env[key]) != str(icu_env.get(key))
        }

        assert not drifted, (
            f"icu-pin-check.yml mirrors the wheel build's toolchain pins so it exercises the same "
            f"setup; these have drifted (wheel, icu-check): {drifted}"
        )


class TestEveryToolchainDownloadSurvivesATransientBlip:
    """All three fetches run on legs where one failed download costs the whole job.

    The macOS x86_64 leg is a ~30-minute cross-compile, so a single transient `gh` failure during
    before-all throws that time away. #1552 added the retry to the pixi fetch for exactly that
    reason; this pins the micromamba fetch to the same shape, since it runs on that same leg.
    """

    @pytest.mark.parametrize(
        ("path", "command"),
        [
            (_PIXI_SH, "gh release download"),
            (_MAMBA_SH, "gh release download"),
        ],
        ids=["pixi-sh", "micromamba-sh"],
    )
    def test_the_download_is_retried(self, path: Path, command: str):
        """Each shell fetch sits inside a three-attempt loop with a backoff."""
        text = path.read_text(encoding="utf-8")
        loop = re.search(r"for attempt in 1 2 3; do(.*?)^done", text, re.S | re.M)

        assert loop, f"{path.name} has no `for attempt in 1 2 3` retry loop"
        assert command in loop.group(1), (
            f"{path.name} has a retry loop but `{command}` is outside it, so the download itself is "
            f"not retried"
        )
        assert "sleep $(( attempt * 10 ))" in loop.group(1), (
            f"{path.name}'s retry loop has no backoff between attempts"
        )
