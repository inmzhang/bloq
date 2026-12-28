"""Check release messages and contributor attribution."""

import json
import os
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

from changelog import release_range, validate
from release_contributors import credits, publication_config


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

    def test_credits_survive_curation_without_pr_links(self):
        # Replay git-cliff's remote metadata without making network requests.
        release = {forge: {"contributors": []} for forge in ("gitlab", "gitea", "bitbucket", "azure_devops")}
        release.update(commits=[], submodule_commits={}, github={"contributors": [
            {"username": user, "pr_labels": [], "is_first_time": False}
            for user in ("contributor", "automation[bot]", None)
        ]})
        with tempfile.TemporaryDirectory() as directory:
            context = Path(directory) / "context.json"
            context.write_text(json.dumps([release]))
            footer = credits("--from-context", str(context))
        packages = tomllib.loads(publication_config(footer))["package"]
        body = next(p["git_release_body"] for p in packages if p["name"] == "bloq")
        self.assertEqual(body, "{{ changelog }}\n\n### Contributors\n\n- @contributor")


if __name__ == "__main__":
    unittest.main()
