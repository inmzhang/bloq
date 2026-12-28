"""Check release messages and contributor attribution."""

import json
import os
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from changelog import release_range, validate
from release_contributors import contributor_range, credits, git_cliff, publication_config


class ChangelogTests(unittest.TestCase):
    def test_valid_messages(self):
        for message in (
            "fix(editor): preserve selection\n\n- Keep normal prose bullets.\n\nAssisted-by: Codex (model)",
            "feat(rust)!: change API\n\nBREAKING CHANGE: use the new API",
            "chore: release v0.2.0",
        ):
            validate(message)

    def test_rejects_ambiguous_metadata(self):
        for message in (
            "Update editor",
            "fix: result\n\n* feat(rust)!: copied change",
            "fix: result\n\n- fix(editor): copied message",
            "feat!: result\n\nBREAKING CHANGE: first\n\nBREAKING-CHANGE: second",
            "feat(rust)!: result without migration guidance",
            "feat(rust)!: result\n\nBREAKING CHANGE: ",
        ):
            with self.subTest(message=message), self.assertRaises(ValueError):
                validate(message)

    def test_release_boundary_excludes_old_history_not_bad_new_messages(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                def git(*args):
                    return subprocess.check_output(["git", *args], text=True).strip()
                git("init", "-q")
                git("config", "user.name", "Fixture")
                git("config", "user.email", "fixture@example.invalid")
                git("commit", "--allow-empty", "-qm", "old metadata")
                Path("tools").mkdir()
                Path("tools/changelog.py").touch()
                git("add", ".")
                git("commit", "-qm", "ci: adopt metadata check")
                adoption = git("rev-parse", "HEAD")
                git("commit", "--allow-empty", "-qm", "bad metadata")
                git("commit", "--allow-empty", "-qm", "fix: later clean tip")
                self.assertEqual(release_range(), adoption + "^..HEAD")
                messages = git("log", "--format=%s", release_range()).splitlines()
                self.assertIn("bad metadata", messages)
                self.assertNotIn("old metadata", messages)
                git("tag", "v0.2.0")
                self.assertEqual(release_range(), git("rev-parse", "HEAD") + "..HEAD")
            finally:
                os.chdir(previous)

    def test_credits_follow_release_ancestry_before_and_after_tagging(self):
        with tempfile.TemporaryDirectory() as directory:
            def git(*args):
                return subprocess.check_output(["git", "-C", directory, *args], text=True).strip()

            git("init", "-q", "-b", "main")
            git("config", "user.name", "Fixture")
            git("config", "user.email", "fixture@example.invalid")
            git("commit", "--allow-empty", "-qm", "old release")
            base = git("rev-parse", "HEAD")
            git("tag", "-a", "v1.0.0", "-m", "previous")
            self.assertEqual(contributor_range(directory), base)
            git("switch", "-qc", "maintenance")
            git("commit", "--allow-empty", "-qm", "maintenance only")
            git("tag", "v1.0.1")
            git("switch", "-q", "main")
            git("commit", "--allow-empty", "-qm", "unconventional change")
            change = git("rev-parse", "HEAD")
            git("commit", "--allow-empty", "-qm", "chore: release v1.1.0")
            head = git("rev-parse", "HEAD")
            self.assertEqual(contributor_range(directory), f"{base}..{head}")
            git("tag", "v1.1.0")
            git("tag", "-a", "v1.1.0-rc.1", "-m", "candidate")
            revision = contributor_range(directory)
            self.assertEqual(revision, f"{base}..{head}")
            (release,) = json.loads(git_cliff("--repository", directory, "--offline", "--context", revision))
            self.assertEqual({c["id"] for c in release["commits"]}, {change, head})

    def test_credits_survive_curation_without_pr_links(self):
        # Replay git-cliff's remote metadata without making network requests.
        release = {forge: {"contributors": []} for forge in ("gitlab", "gitea", "bitbucket", "azure_devops")}
        release.update(commits=[], submodule_commits={})
        with tempfile.TemporaryDirectory() as directory:
            context = Path(directory) / "context.json"

            def render(*users):
                release["github"] = {"contributors": [
                    {"username": user, "pr_labels": [], "is_first_time": False} for user in users
                ]}
                context.write_text(json.dumps([release]))
                return credits("--from-context", str(context))

            footer = render("second", "automation[bot]", None, "first")
            self.assertEqual(render("automation[bot]", None), "")
        packages = tomllib.loads(publication_config(footer))["package"]
        body = next(p["git_release_body"] for p in packages if p["name"] == "bloq")
        self.assertEqual(body, "{{ changelog }}\n\n### Contributors\n\n- @first\n- @second")

    def test_missing_release_template_stops_publication(self):
        with tempfile.TemporaryDirectory() as directory, patch("release_contributors.ROOT", Path(directory)):
            (Path(directory) / "release-plz.toml").write_text("[workspace]")
            with self.assertRaisesRegex(ValueError, "release body template"):
                publication_config("credits")


if __name__ == "__main__":
    unittest.main()
