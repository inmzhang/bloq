"""Render git-cliff credits independently of the curated release notes."""

import argparse
import json
from pathlib import Path
import re
import subprocess

from changelog import git, stable_release_commits
from workspace_version import ROOT


def contributor_range(root=ROOT):
    # Skip HEAD's own tag on retries. A literal SHA also makes git-cliff
    # fetch GitHub metadata for this exact commit, even off the default branch.
    head, *parents = git("-C", str(root), "rev-list", "--first-parent", "HEAD").splitlines()
    releases = stable_release_commits(root)
    for sha in parents:
        if sha in releases:
            return f"{sha}..{head}"
    return head


def git_cliff(*args):
    return subprocess.check_output([
        "uvx", "--from", "git-cliff==2.14.2", "git-cliff", "--config", "tools/release-contributors.toml",
        "--strip", "all", *args,
    ], cwd=ROOT, text=True).strip()


def credits(*args):
    authors = git_cliff(*args)
    return f"\n\n### Contributors\n\n{authors}" if authors else ""


def publication_config(footer):
    body = json.dumps("{{ changelog }}" + footer)
    config, count = re.subn(
        r'^git_release_body = """.*?^"""$', lambda _: "git_release_body = " + body,
        (ROOT / "release-plz.toml").read_text(), flags=re.MULTILINE | re.DOTALL,
    )
    if count != 1:
        raise ValueError("Expected one release body template in release-plz.toml")
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="write a temporary release-plz config instead of printing credits")
    args = parser.parse_args()
    footer = credits("--github-repo", "inmzhang/bloq", contributor_range())
    if args.config:
        args.config.write_text(publication_config(footer))
    else:
        print(footer)
