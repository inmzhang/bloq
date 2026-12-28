# Releases

Bloq publishes its Rust crates, Python wheels/sdist (`bloq-py`), and native CLI
and editor binaries in lockstep under a single shared semantic version
(`workspace.package.version` in `Cargo.toml`). Website deployment and versioned
documentation snapshot promotion are independent workflows (see
[Website Maintenance](site-maintenance.md)).

## Publication pipeline

```mermaid
flowchart LR
  changes["Merged main commits"] --> pr["release-plz PR<br/>version + CHANGELOG.md"]
  pr --> crates["Publish crates.io packages"]
  crates --> tag["Git tag vX.Y.Z + GitHub Release"]
  tag --> python["PyPI wheels + sdist"]
  tag --> binaries["CLI + desktop editor archives"]
```

:::{important}
Automated registry and binary uploads in GitHub Actions require the repository
variable `RELEASE_PUBLISH_ENABLED=true` (disabled by default so release
candidates and manual dispatches can build and test without uploading). This
variable does not restrict local manual CLI uploads.
:::

## Published distributions and lockstep versioning

| Distribution | Published identifier |
| --- | --- |
| Public Rust facade | `bloq` |
| Standalone Rust near-Clifford simulator | `bloq_sim` |
| Rust CLI package / binary | `bloq-cli` / `bloq` |
| Headless editor library & web worker | `bloq_editor_worker` |
| Desktop editor package / binary | `bloq_editor` |
| Python PyPI distribution / module & CLI | `bloq-py` / `bloq` |

Internal workspace dependencies pin exact sibling versions (`=X.Y.Z`), and
Maturin derives `bloq-py`'s version directly from `Cargo.toml`. `bloq_py`,
`bloq_test`, and `xtask` are never published to crates.io. Note that the bare
name `bloq` on PyPI belongs to an unrelated third-party project; Python users
must install `bloq-py`.

Between releases, `main` carries a `-dev` suffix (for example, `0.3.1-dev`,
normalized by Python packaging metadata to `0.3.1.dev0`). The workflow
`.github/workflows/post-release.yml` opens a `chore/` PR only after the GitHub
Actions jobs for crates.io, PyPI, and all platform binaries succeed for the
tagged commit. The PR advances the workspace version, exact internal requirements,
and both Cargo lockfiles. Manual CLI uploads require the development bump in
Route B2. Use `just set-version VERSION` to adjust a release candidate.

(changelog)=
## Changelog generation and release metadata

Release-plz maintains `CHANGELOG.md` and the open `release-plz-` PR body via
`cliff.toml` (scheduled daily at 02:17 UTC or dispatched manually via
`gh workflow run release-plz.yml --repo inmzhang/bloq --ref main`). Preview
unreleased notes locally with `just changelog`.

### Curation hold protocol

1. Refresh the open `release-plz-` PR against current `main` and wait for all
   generation runs to finish.
2. Apply the `release-notes-reviewed` label to freeze automated regeneration on
   that PR (CI and publication jobs remain active).
3. Audit the full diff since the preceding stable tag and edit pending notes in
   `CHANGELOG.md` and the PR description together—verifying migration guidance
   and Python/editor coverage while leaving all previously released sections and
   generated version headings untouched.
4. Inspect the final squash-merge commit message before merging. To incorporate
   newer `main` commits later, remove `release-notes-reviewed`, allow
   regeneration to complete, and repeat curation.

### Commit scopes and metadata gate

`cliff.toml` groups commits by Conventional Commit scope into **Python API**
(`python`, `py`), **Rust API and compiler** (`rust`, `graph`, `compile`, `ir`,
`stim`, `sim`, `vm`), **Editor** (`editor`), **CLI** (`cli`), **Workflows and
packaging** (`ci`, `build`, `workflows`, `release`), **Documentation** (`docs`),
**Dependencies** (`deps`), and **General** (unscoped commits other than `docs`,
`ci`, and `build`), subdivided into Added, Fixed, Performance, and Changed.

The required **Release metadata** workflow (`tools/changelog.py`) validates
proposed squash-merge PR metadata and first-parent commits pushed to `main`
since adoption or the latest stable tag. Record breaking changes in a single
consolidated `BREAKING CHANGE:` footer and keep user-facing migration steps in
`docs/`.

## Credentials and pre-release verification

- **crates.io:** `CARGO_REGISTRY_TOKEN` (`crates-io` environment) plus
  `RELEASE_PLZ_TOKEN` (Contents + Pull requests write access so tag/release
  events trigger downstream workflows).
- **PyPI:** OIDC [Trusted Publisher](https://docs.pypi.org/trusted-publishers/)
  bound to `inmzhang/bloq`, workflow `pypi.yml`, environment `pypi` (or a
  project-scoped PyPI API token for manual `uv publish`).

Before publishing any candidate (illustrated below for `0.3.0`; substitute the
target version), verify third-party license inventories and run the full CI and
preview site dispatches on the exact candidate commit:

```sh
cargo fetch --locked
uv run --no-project python tools/third_party_licenses.py --check
gh workflow run ci.yml --repo inmzhang/bloq --ref main
gh workflow run website.yml --repo inmzhang/bloq --ref main -f publish=false
```

(If dependencies changed, regenerate both `THIRD-PARTY-NOTICES.txt` and
`bloq_py/THIRD-PARTY-NOTICES.txt` by running `tools/third_party_licenses.py`
without `--check`, reviewing `tools/third_party_licenses.json` overrides.)

| Pre-release gate | Required evidence |
| --- | --- |
| `just ci` & `just test-full` | Formatting, Clippy, MSRV, doctests, release-mode ignored suites, Python types/tests, and Sphinx |
| PyPI build workflow | `abi3-py310` wheels (`manylinux` `x86_64`, macOS `arm64`, Windows `x86_64`) smoke-tested on Python 3.10, plus `sdist` source build verified on Python 3.12 |
| Website preview artifact | Sphinx, rustdoc, and remapped WebGPU editor/worker WASM pass `site-check` |
| Binary & desktop archives | Released `bloq` and `bloq_editor` archives carry executables/bundles at the expected layout (`just editor-package-check` unit-tests the packager against a synthetic binary) |

## Publication routes

### Route A: Automated release-plz publication

With `RELEASE_PUBLISH_ENABLED=true`, merging the reviewed `release-plz-` PR
publishes the Rust crates in dependency order and creates the `vX.Y.Z` tag and
GitHub Release (`git_release_type = "auto"`, `git_release_latest = true`),
automatically triggering PyPI wheel/sdist publication and CLI/editor binary
uploads.

Before publishing, the workflow runs `python3 tools/release_contributors.py`
to collect commit authors since the previous stable tag. It checks GitHub's
paginated comparison against the local commit range and stops if they differ.
For commits with `Co-authored-by:` trailers, the script also looks up the
co-authors on GitHub. Each linked human author gets one GitHub mention.
Unlinked authors appear by Git name. Bot-only releases omit the section.
The workflow adds these credits to a temporary release-plz config,
so editing PR links in the changelog cannot remove a contributor. Run the
command above on the release commit to preview the credits.

(manual-cargo-publication)=
### Route B1: Manual Cargo publication

Keep `RELEASE_PUBLISH_ENABLED=false`. Authenticate locally (`cargo login` or
`CARGO_REGISTRY_TOKEN`) and publish crates in strict topological order—running
`cargo publish -p <CRATE> --dry-run --locked` once upstream predecessors finish
indexing, never passing `--allow-dirty` or `--no-verify`:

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

(manual-pypi-publication)=
### Route B2: Manual PyPI publication and GitHub tag

Download the four verified wheel/sdist artifacts from the single CI or
build-only `pypi.yml` run matching the candidate `headSha` (never upload local
non-`manylinux` `target/wheels/` builds):

```sh
gh run view RUN_ID --repo inmzhang/bloq --json headSha,status,conclusion
gh run download RUN_ID --repo inmzhang/bloq --name wheels-x86_64-unknown-linux-gnu --dir target/pypi-0.3.0-RUN_ID
gh run download RUN_ID --repo inmzhang/bloq --name wheels-aarch64-apple-darwin --dir target/pypi-0.3.0-RUN_ID
gh run download RUN_ID --repo inmzhang/bloq --name wheels-x86_64-pc-windows-msvc --dir target/pypi-0.3.0-RUN_ID
gh run download RUN_ID --repo inmzhang/bloq --name sdist --dir target/pypi-0.3.0-RUN_ID
```

Verify three `bloq_py-0.3.0-cp310-abi3-*.whl` wheels and `bloq_py-0.3.0.tar.gz`,
run a `--dry-run` check, upload with a project-scoped token read silently from
`stdin`, and unset the token:

```sh
read -r -s -p 'PyPI API token: ' UV_PUBLISH_TOKEN
printf '\n'
export UV_PUBLISH_TOKEN
uv publish --trusted-publishing never --publish-url https://upload.pypi.org/legacy/ \
  --check-url https://pypi.org/simple --dry-run \
  'target/pypi-0.3.0-RUN_ID/*.whl' 'target/pypi-0.3.0-RUN_ID/*.tar.gz'
uv publish --trusted-publishing never --publish-url https://upload.pypi.org/legacy/ \
  --check-url https://pypi.org/simple \
  'target/pypi-0.3.0-RUN_ID/*.whl' 'target/pypi-0.3.0-RUN_ID/*.tar.gz'
unset UV_PUBLISH_TOKEN
```

Once both crates.io and PyPI artifacts are live, extract **only the candidate
version's section** from `CHANGELOG.md` into `target/release-notes.md` (do not
pass the entire multi-release changelog), push the annotated tag, and create the
GitHub Release:

```sh
mkdir -p target
# Write only the 0.3.0 release notes section to target/release-notes.md, then:
python3 tools/release_contributors.py >> target/release-notes.md
git tag -a v0.3.0 -m "Bloq 0.3.0"
git push origin refs/tags/v0.3.0
gh release create v0.3.0 --repo inmzhang/bloq --verify-tag --latest --title "v0.3.0" --notes-file target/release-notes.md
```

Because `.github/workflows/binaries.yml` runs a single `upload` job gated on
`RELEASE_PUBLISH_ENABLED=true` (and does not emit downloadable build-only
workflow artifacts), attach the CLI and desktop-editor archives after creating
the GitHub Release by temporarily setting `RELEASE_PUBLISH_ENABLED=true`,
dispatching `gh workflow run binaries.yml --repo inmzhang/bloq -f tag=v0.3.0`,
verifying the attached release archives and `.sha256` checksums, and resetting
`RELEASE_PUBLISH_ENABLED=false` if automated publishing should remain held.

Manual Cargo and PyPI uploads leave the workflow's publication checks
unsatisfied. Once you have verified all uploads, create a `chore/` branch from
current `main` and run `just start-dev`. Review the changes to `Cargo.toml`,
`Cargo.lock`, and `docs/examples/Cargo.lock`, then open a PR against `main`.

## Post-publication verification and recovery

Verify fresh-environment binary installation outside the repository checkout:

```sh
uv venv --python 3.10 target/release-install
uv pip install --python target/release-install/bin/python --only-binary=:all: "bloq-py==0.3.0"
target/release-install/bin/python -c "import bloq; assert bloq.__version__ == '0.3.0'"
target/release-install/bin/bloq compile --gallery cnot -d 3 --quiet -o target/release-install/cnot.stim
cargo install bloq-cli --version 0.3.0 --locked --root target/release-cargo-install
target/release-cargo-install/bin/bloq --version
```

Preview the tagged website and stable alias before deployment.

```sh
gh workflow run website.yml --repo inmzhang/bloq --ref main -f release_tag=v0.3.0 -f make_stable=true -f publish=false
```

Inspect the preview artifact and confirm the workflow passed. Then explicitly
enable publication (`publish` defaults to `false`).

```sh
gh workflow run website.yml --repo inmzhang/bloq --ref main -f release_tag=v0.3.0 -f make_stable=true -f publish=true
```

### Failure recovery

Multi-registry publication is non-atomic, and published registry filenames and
website tag snapshots are immutable:

- **Interrupted crate, wheel, or binary job:** Re-run failed jobs at the exact
  same commit and tag (`gh run rerun RUN_ID --failed --repo inmzhang/bloq`);
  `uv publish --check-url` skips already-uploaded files with matching hashes.
- **Defective uploaded artifact:** Never delete/re-upload a PyPI filename or
  move a published Git tag. Set `RELEASE_PUBLISH_ENABLED=false` if needed and
  prepare a new patch version.
