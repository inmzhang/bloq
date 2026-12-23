# Releases

Bloq releases the Rust workspace, Python package, and application binaries
from one shared version. Website publication is separate; see
[Website maintenance](site-maintenance.md).

## Release flow

```mermaid
flowchart LR
  changes["Reviewed changes"] --> pr["release-plz PR
version + changelog"]
  pr --> crates["Publish Rust crates"]
  crates --> tag["Version tag + release"]
  tag --> python["Python wheels + source archive"]
  tag --> binaries["CLI + editor archives"]
```

:::{important}
GitHub Actions publication is disabled by default. Registry and binary publishing
jobs require `RELEASE_PUBLISH_ENABLED=true`. Keep it unset or false while preparing
a release or publishing manually. This variable does not gate local CLI uploads.
:::

CI checks platform wheels and source installations for relevant PRs. The
[PyPI workflow](../.github/workflows/pypi.yml) uses the same checks for tag and
manual builds. See [website maintenance](site-maintenance.md) for site previews
and publication.
Binary release builds use the checked-in Cargo lockfile. Security audits cover
dependency PRs, dependency changes on `main`, and new advisories each week.

## Names and versions

| Distribution | Name |
| --- | --- |
| Rust library | `bloq` |
| Standalone Rust simulator | `bloq_sim` |
| Rust CLI package / executable | `bloq-cli` / `bloq` |
| Headless editor library and web worker | `bloq_editor_worker` |
| Desktop editor package / executable | `bloq_editor` |
| Python distribution / import | `bloq-py` / `bloq` |

Install `bloq-py` for Python. PyPI's `bloq` is an unrelated package; installing
both in one environment can conflict because they share the import name.

All packages inherit `workspace.package.version`; internal Rust dependencies
use exact versions. Maturin reads that same version for Python. Release-plz
updates the version and internal requirements together. Routine publication
requires a merged release PR; the first publication uses the explicit bootstrap
procedure below. `bloq_py`, `bloq_test`, and `xtask` are not published
to crates.io.

Python-only changes ship with the next workspace release. For an earlier
Python release, prepare a reviewed `release-plz-` branch that updates the shared
version, exact internal requirements, and lockfile together, and generates its
changelog with release-plz. Do not set a separate Python version or replace
inherited Cargo versions.

## Changelog

Release-plz generates `CHANGELOG.md` and the release PR description from
repository-wide history since the previous stable tag. `just changelog` previews
that generated draft; it does not include later editorial corrections.
Release PRs refresh daily at 02:17 UTC (10:17 Asia/Shanghai), or on demand with
`gh workflow run release-plz.yml --repo inmzhang/bloq --ref main`.
Publication remains a separate action when the reviewed release PR is merged.

Before curating a release:

1. Refresh the release PR against current `main` and wait for generation to finish.
2. Apply `release-notes-reviewed` to the open `release-plz-` PR. Confirm no generation
   run is still active. The label gates the entire preparation job, including
   manual dispatches, but does not disable CI or publication.
3. Review the diff since the previous stable release. Correct pending entries in
   `CHANGELOG.md` and the PR description together: include missing migrations,
   remove inherited or duplicate notices, and cover Python and editor changes.
   Preserve already released entries and generated version headings.
4. Review checks and the final squash message before merging. The hold freezes
   the candidate; it does not include later changes on `main`. To refresh, remove
   the label, regenerate, then repeat the review and reapply the hold.

The hold takes effect only once this workflow is on `main`; adding the label
before then does not protect manual edits. It also does not stop a run already
in progress or a local release-plz command. Do not curate until both are idle.

The configuration follows [git-cliff's scoped template](https://github.com/orhun/git-cliff/blob/v2.14.2/examples/scoped.toml):
Conventional Commit scopes group entries into Python API (`python` or `py`),
Rust API and compiler (`rust`, `graph`, `compile`, `ir`, `stim`, `sim`, `vm`), editor,
CLI, workflows and packaging (`ci`, `build`, `workflows`, `release`), documentation
(`docs`), and dependencies (`deps`). Each area has Added, Fixed, Changed, or
Performance subsections. Unscoped `docs` and `ci` commits use their corresponding
areas; other unscoped changes remain under General. Use meaningful scopes in
commit messages and squash-merge titles rather than inferring intent from files.

The **Release metadata** workflow validates proposed PR titles/bodies and actual
new first-parent messages on each push to `main`. Preparation and publication
check the pending release's first-parent messages, starting at adoption of this
checker or after the latest stable release, whichever is later. The adoption
boundary is discovered from Git history, not a hardcoded commit ID.
Pre-adoption history is not rejected or rewritten; there are no per-commit repairs.
A later clean commit cannot mask a failed message in the same pending release.
If this gate fails after a merge, stop automated release preparation/publication
and review the offending metadata and migration notes with a maintainer. Curation
alone does not bypass the gate; the manual release procedure requires separate
maintainer review and approval.
This is format validation, not a guarantee of semantic documentation accuracy.

Configure GitHub's squash default to **PR title and description**, and require
**Release metadata** alongside **CI** in the main ruleset. Keep the final merge
message specific to the PR, with one consolidated migration footer when needed;
GitHub allows that message to be edited after the checks pass.

Record migration details in `BREAKING CHANGE:` footers and the relevant user
documentation; breaking entries retain the footer. Review generated notes in the
release PR. Release and development-version housekeeping is omitted. Package
changes still determine release eligibility and versions; Python, documentation,
and workflow changes outside publishable crates join the next eligible release.

## Stable release versions

The first stable release is `0.1.0`, tagged `v0.1.0`. Prepare subsequent stable
versions in reviewed release PRs.

| Surface | Published release |
| --- | --- |
| Cargo manifests and exact internal dependencies | `0.1.1` |
| Git tag and GitHub release | `v0.1.1` |
| Python wheel and source archive metadata | `0.1.1` |
| `bloq.__version__` and CLI version | `0.1.1` |

Maturin converts SemVer into Python's version spelling automatically. Keep the
shared Cargo version as the source of truth. Review release-plz's version and
changelog PR before merging. Update the shared version, all exact internal
requirements, and both Cargo lockfiles together.

Python environments, local artifact builds, and PyPI uploads use uv. Maturin
remains the Rust build backend; its CI action supplies the manylinux wheel build.

`git_release_type = "auto"` creates a stable GitHub release for `0.1.1`.
`git_release_latest = true` makes it GitHub's Latest release. Version-specific
binary links use `/releases/download/v0.1.1/`; links to the current stable
binaries can use `/releases/latest/download/`.

## Development versions after a release

Between releases, `main` uses a version such as `0.1.2-dev`. Cargo and
`bloq.__version__` retain that spelling; Python package metadata normalizes it to
`0.1.2.dev0`. The suffix stays unchanged throughout the development cycle.

After Rust, Python, and binary publication succeeds, the
[post-release workflow](../.github/workflows/post-release.yml) opens a PR for the
next development version. Review its checks and merge it. The PR updates the
shared version, exact internal requirements, and both Cargo lockfiles.
Release-plz prepares the next stable version in a separate release PR.

For manual publication, run `just start-dev` on a `chore/` branch after verifying
all uploads, then open a PR. To adjust a release candidate, use
`just set-version VERSION` and regenerate its pending changelog with release-plz.

## Release credentials

Rust publication uses `CARGO_REGISTRY_TOKEN` in the `crates-io` environment and
repository secret `RELEASE_PLZ_TOKEN`. The GitHub token needs repository Contents
and Pull requests write access. It also triggers downstream workflows when
release-plz creates tags, releases, and development PRs.

Python publication uses a [PyPI trusted publisher](https://docs.pypi.org/trusted-publishers/)
for `bloq-py`, repository `inmzhang/bloq`, workflow `pypi.yml`, and environment
`pypi`. Manual uploads use a project-scoped PyPI token.

`RELEASE_PUBLISH_ENABLED=true` enables Actions publication. Manual CI and PyPI
workflow dispatches build and test without uploading packages.

## Prepare and publish a release

The examples below target `0.1.1`; replace that version when preparing a later
release.

Choose release-plz or [manual Cargo](#manual-cargo-publication) and
[uv uploads](#manual-pypi-publication). For the fully manual route, keep
`RELEASE_PUBLISH_ENABLED` false throughout; the build-only workflow still works.

Finish the checks below against the reviewed release commit. Dispatch CI on
`main` to run every suite, build all supported wheels, rebuild the source archive,
and check documentation and web compilation. Dispatch the website workflow
separately to assemble its preview without publishing:

```sh
gh workflow run ci.yml --repo inmzhang/bloq --ref main
gh workflow run website.yml --repo inmzhang/bloq --ref main -f publish=false
gh run list --repo inmzhang/bloq --workflow ci.yml
```

Review the wheel, source-archive, and site artifacts from that commit. Confirm
license copies, package contents, typing files, dependency resolution, and the
release version in artifact metadata.

### Release-plz publication

Review the release PR's stable version, changelog, and checks. With publication
enabled, merging the PR publishes Rust crates and creates the version tag and
GitHub release. The tag triggers Python publication; the GitHub release triggers
binary uploads. Verify all uploads before announcing the release.

If publication is interrupted, use **Re-run failed jobs** at the same commit and
version. Do not move the tag or bump the version to retry an upload.

### Manual Cargo publication

Authenticate locally with `cargo login` or privately supply
`CARGO_REGISTRY_TOKEN`; GitHub secrets are not needed for this route.

For CLI publication, use the following order, which also respects retained
versioned dev dependencies. Before each upload, run
`cargo publish -p NAME --dry-run --locked` after predecessors are available on
crates.io. Then publish that crate with
`--locked`, without `--allow-dirty` or `--no-verify`:

```sh
cargo publish -p bloq_utils --locked
cargo publish -p bloq_circuit --locked
cargo publish -p bloq_graph --locked
cargo publish -p bloq_viz --locked
cargo publish -p bloq_ir --locked
cargo publish -p bloq_compile --locked
cargo publish -p bloq_stim --locked
cargo publish -p bloq-cli --locked
cargo publish -p bloq_editor_worker --locked
cargo publish -p bloq_editor --locked
cargo publish -p bloq_sim --locked
cargo publish -p bloq_vm --locked
cargo publish -p bloq --locked
```

Wait for registry indexing between dependent uploads. Do not publish `bloq_py`,
`bloq_test`, or `xtask`. After all publishable crates and the Python uploads below are
verified, create and push only the `v0.1.1` tag, then create the stable GitHub
release. Prepare reviewed notes in a local file and pass them with `--notes-file`:

```sh
mkdir -p target
cp CHANGELOG.md target/release-notes.md
git tag -a v0.1.1 -m "Bloq 0.1.1"
git push origin refs/tags/v0.1.1
gh release create v0.1.1 --repo inmzhang/bloq --verify-tag --latest --title "v0.1.1" --notes-file target/release-notes.md
```

Choose release-plz or the combined manual Cargo/PyPI route. Keep the tag fixed
once published.

### Manual PyPI publication

Use the package artifacts from the CI or build-only PyPI run prepared above.
Confirm its `headSha` equals the
reviewed release commit, then download all four named artifacts from that one
run into a new directory. Replace `RUN_ID` in both the command and directory name:

```sh
gh run view RUN_ID --repo inmzhang/bloq --json headSha,status,conclusion
gh run download RUN_ID --repo inmzhang/bloq --name wheels-x86_64-unknown-linux-gnu --dir target/pypi-0.1.1-RUN_ID
gh run download RUN_ID --repo inmzhang/bloq --name wheels-aarch64-apple-darwin --dir target/pypi-0.1.1-RUN_ID
gh run download RUN_ID --repo inmzhang/bloq --name wheels-x86_64-pc-windows-msvc --dir target/pypi-0.1.1-RUN_ID
gh run download RUN_ID --repo inmzhang/bloq --name sdist --dir target/pypi-0.1.1-RUN_ID
```

Expect three `bloq_py-0.1.1-cp310-abi3-*.whl` files (manylinux x86_64,
macOS ARM64, Windows x86_64) and `bloq_py-0.1.1.tar.gz`. Inspect their metadata,
licenses, and contents; retain their SHA-256 hashes. Do not upload a mixed local
`target/wheels/` directory or the local `linux_x86_64` wheel.

For a new PyPI project, create an account-scoped API token. After the first
upload creates `bloq-py`, replace it with a project-scoped token. A pending
Trusted Publisher authenticates Actions, not a local terminal. Supply the token
through a password manager or a hidden Bash prompt; do not pass it in arguments:

```sh
read -r -s -p 'PyPI API token: ' UV_PUBLISH_TOKEN
printf '\n'
export UV_PUBLISH_TOKEN
uv publish --trusted-publishing never --publish-url https://upload.pypi.org/legacy/ \
  --check-url https://pypi.org/simple --dry-run \
  'target/pypi-0.1.1-RUN_ID/*.whl' 'target/pypi-0.1.1-RUN_ID/*.tar.gz'
```

The dry run does not upload files or prove registry authorization. After reviewing
it, upload those exact artifacts and clear the token from the shell:

```sh
uv publish --trusted-publishing never --publish-url https://upload.pypi.org/legacy/ \
  --check-url https://pypi.org/simple \
  'target/pypi-0.1.1-RUN_ID/*.whl' 'target/pypi-0.1.1-RUN_ID/*.tar.gz'
unset UV_PUBLISH_TOKEN
```

Keep the publishing variable false for this route. On a partial upload, retry
with the same files and `--check-url`; uv skips files already present with matching
hashes. PyPI filenames cannot be replaced, including after deletion. If an uploaded
artifact is wrong, stop and prepare a new version instead of rebuilding that filename.

## Check the release candidate

| Check | Evidence |
| --- | --- |
| `just ci` | Formatting, build variants, documentation, Rust and Python tests |
| `just test-full` | Release-mode coverage including ignored cases |
| Manual PyPI workflow | Installed wheels and source archive tested; no publication |
| Website artifact | Documentation and generated APIs agree with the candidate |
| Binary archives | Executables at archive root; target and package names agree |

```sh
just changelog     # preview unreleased notes
just py-build      # build a local wheel
just py-sdist      # build a local source archive
```

The Python workflow builds `abi3-py310` wheels for Linux x86_64 (manylinux),
macOS ARM64, and Windows x86_64. It tests installed wheels on Python 3.10,
including the `bloq` console script, and rebuilds the source archive separately.
A wheel should work without Cargo on PATH; a source build requires Rust. Local
`just py-build` wheels may have a native `linux_x86_64` tag that PyPI rejects.
Use the workflow's manylinux wheels for upload, rather than that local smoke-test
artifact.

CLI/editor archives cover Linux x86_64, macOS ARM64, and Windows x86_64. They
support GitHub downloads and cargo-binstall. The CLI metadata maps package
`bloq-cli` to archive `bloq-<target>`; keep that URL synchronized with the binary
workflow. Desktop binaries are unsigned, and Linux still needs system display
and audio libraries.

Editor releases also include desktop archives for macOS and Linux. macOS
archives contain **Bloq Editor.app**; Linux archives include a launcher, icon,
and `install.py` for user-local installation. Windows executables embed the app
icon. Build with `just editor-package` (Python 3.11+) and check the package layouts
with `just editor-package-check`. Bare binary archives remain available for
cargo-binstall.

Inspect package-local Apache-2.0 license copies, Python typing files, gallery
data, and command entry points. Include breaking API changes and Python-only
changes in the release notes.

Wheels and binary archives include `THIRD-PARTY-NOTICES.txt`; editor archives
also retain the bundled font licenses. Check the dependency notices before
building release artifacts:

```sh
cargo fetch --locked
uv run --no-project python tools/third_party_licenses.py --check
```

After changing dependencies, run the script without `--check` and review both
generated inventories. The root notice covers the entire workspace, including
optional verification and test dependencies. The wheel notice covers normal
and build dependencies of `bloq_py` across Cargo targets. The script collects
license files from the locked Cargo sources,
including vendored native libraries and fonts. Crates that omit those files use
version-specific upstream notices and declared license texts recorded in
`tools/third_party_licenses.json`; review that file when updating those crates.

## Verify uploads and install the release

Confirm all publishable Rust packages list `0.1.1` under the expected owners,
PyPI lists `bloq-py==0.1.1` with all supported wheels and the source archive,
and the GitHub release contains CLI/editor archives and checksums. Verify
installation in a fresh environment, outside the source checkout:

```sh
uv venv --python 3.10 target/release-install
uv pip install --python target/release-install/bin/python --only-binary=:all: "bloq-py==0.1.1"
target/release-install/bin/python -c "import bloq; assert bloq.__version__ == '0.1.1'"
target/release-install/bin/bloq --version
target/release-install/bin/bloq compile --gallery cnot -d 3 --quiet -o target/release-install/cnot.stim
cargo install bloq-cli --version 0.1.1 --locked --root target/release-cargo-install
target/release-cargo-install/bin/bloq --version
```

The venv and executable paths above are for Linux/macOS; on Windows use
`Scripts/python.exe` and `Scripts/bloq.exe`. Users can add the Rust facade with
`cargo add bloq@=0.1.1`, and install the Python CLI with
`uv tool install "bloq-py==0.1.1"`. Explicit versions select the release without
accidentally installing a placeholder or an unrelated Python project.

Website publication is separate. Use `release_tag=v0.1.1` and `make_stable=true`
to build its retained documentation snapshot and stable alias. Review the website
artifact with `publish=false` before publishing it. Set
`RELEASE_PUBLISH_ENABLED=false` again if you want a manual hold until the next
release. That stops future Actions uploads; it does not undo
an upload or cancel one already running.

## Recover an interrupted release

Workspace publication is not atomic. Verify all published crates and downstream
workflows before announcing completion.

| Failure | Recovery |
| --- | --- |
| Registry rate limit or interrupted crate publication | Follow the registry retry guidance and rerun the failed job at the same commit |
| Python publication | Rerun failed jobs for the same tag |
| Missing CLI/editor assets | Rerun the failed platform job; dispatch Binaries with the existing tag only if there is no run to retry |
| Future publication must stop | Set the publishing variable to false; this does not undo uploads or stop an already-running job |

Published versions are immutable. Do not bump versions or move/delete tags just
to retry an incomplete run. Keep the website's retained release snapshots intact.

Use **Re-run failed jobs**, or the equivalent CLI command, to preserve successful
platform builds and uploads:

```sh
gh run rerun RUN_ID --failed --repo inmzhang/bloq
```
