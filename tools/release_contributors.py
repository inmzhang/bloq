"""Credit commit authors across the release even when PR links are edited out."""

import argparse
import json
from pathlib import Path
import re
import subprocess

from changelog import git
from post_release import github_items
from workspace_version import ROOT, release_baseline


def coauthors(sha):
    # GitHub resolves squash trailers to accounts, including users who only
    # contributed to a bot's PR. The first author is already in the REST result.
    query = """
    query($sha: GitObjectID!, $endCursor: String) {
      repository(owner: "inmzhang", name: "bloq") {
        object(oid: $sha) {
          ... on Commit {
            authors(first: 100, after: $endCursor) {
              nodes { name email user { login } }
              pageInfo { hasNextPage endCursor }
            }
          }
        }
      }
    }
    """
    pages = json.loads(subprocess.check_output(
        ["gh", "api", "graphql", "--paginate", "--slurp", "-f", f"query={query}", "-f", f"sha={sha}"],
        text=True,
    ))
    authors = [a for page in pages for a in page["data"]["repository"]["object"]["authors"]["nodes"]]
    return authors[1:]


def author_credit(account, actor, sha):
    login = account["login"] if account else ""
    name = (actor.get("name") or "").strip()
    # GraphQL can return a bot as a User with a different display login.
    if (account and account.get("type") == "Bot") or any(
        "[bot]" in value.casefold() for value in (name, login, actor.get("email") or "")
    ):
        return None
    if login:
        return "@" + login
    if not name:
        raise ValueError(f"Missing author for {sha}")
    # Keep unlinked names literal in both Markdown and the release template.
    return re.sub(r"[^\w ]|_", lambda m: f"&#{ord(m[0])};", name)


def contributors(base, head):
    expected = set(git("-C", str(ROOT), "rev-list", f"{base}..{head}").splitlines())
    commits = github_items(
        f"repos/inmzhang/bloq/compare/{base}...{head}?per_page=100", "commits",
    )
    if not expected or {commit["sha"] for commit in commits} != expected:
        raise ValueError(f"GitHub comparison does not cover the release range {base}..{head}")

    authors = set()
    for commit in commits:
        metadata = commit["commit"]
        authors.add(author_credit(commit["author"], metadata["author"], commit["sha"]))
        if re.search(r"^co-authored-by:", metadata["message"], re.I | re.M):
            for actor in coauthors(commit["sha"]):
                authors.add(author_credit(actor["user"], actor, commit["sha"]))
    authors.discard(None)
    if not authors:
        return ""
    ordered = sorted(authors, key=lambda name: (name.casefold(), name))
    return "\n\n### Contributors\n\n" + "\n".join(f"- {name}" for name in ordered)


def publication_config(config, credits):
    body = json.dumps("{{ changelog }}" + credits, ensure_ascii=False)
    config, count = re.subn(
        r'^git_release_body = """.*?^"""$', lambda _: "git_release_body = " + body,
        config, flags=re.MULTILINE | re.DOTALL,
    )
    if count != 1:
        raise ValueError("Expected one release body template in release-plz.toml")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="write a temporary release-plz config instead of printing credits")
    args = parser.parse_args()
    credits = contributors(release_baseline(), git("-C", str(ROOT), "rev-parse", "HEAD").strip())
    if args.config:
        args.config.write_text(publication_config((ROOT / "release-plz.toml").read_text(), credits))
    else:
        print(credits)


if __name__ == "__main__":
    main()
