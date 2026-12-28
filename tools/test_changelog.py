"""Check release messages and contributor attribution."""

import os
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from changelog import release_range, validate
from release_contributors import author_credit, contributors, publication_config
from workspace_version import release_baseline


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


class ContributorTests(unittest.TestCase):
    def test_release_baseline_before_and_after_tagging(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                subprocess.run(["git", *args], cwd=root, check=True)

            git("init", "-q")
            git("config", "user.name", "Fixture")
            git("config", "user.email", "fixture@example.invalid")
            git("commit", "--allow-empty", "-qm", "previous release")
            git("tag", "v0.2.0")
            git("commit", "--allow-empty", "-qm", "new release")
            manifest = root / "Cargo.toml"
            manifest.write_text('workspace.package.version = "0.3.0"')
            self.assertEqual(release_baseline(root), "v0.2.0")
            git("tag", "v0.3.0")
            self.assertEqual(release_baseline(root), "v0.2.0")
            manifest.write_text('workspace.package.version = "0.3.1-dev"')
            self.assertEqual(release_baseline(root), "v0.3.0")

    @patch("release_contributors.git", return_value="a\nb\nc\nd\n")
    @patch("release_contributors.github_items")
    @patch("release_contributors.coauthors")
    def test_curated_notes_keep_all_human_authors(self, coauthors, items, _git):
        author = {"type": "User", "login": "contributor"}
        metadata = {"author": {"name": "Other Author"}, "message": "fix: example"}
        items.return_value = [
            {"sha": "a", "author": author, "commit": metadata},
            {"sha": "b", "author": author, "commit": metadata},
            {"sha": "c", "author": {"type": "Bot", "login": "automation[bot]"},
             "commit": {"author": {}, "message": "fix: update\n\nCo-authored-by: Sam <sam@example.org>"}},
            {"sha": "d", "author": None, "commit": metadata},
        ]
        coauthors.return_value = [
            {"name": "Sam", "user": {"login": "sam"}},
            {"name": "automation[bot]", "user": {"login": "automation"}},
        ]
        credits = contributors("v1.0.0", "head")
        config = Path(__file__).resolve().parents[1] / "release-plz.toml"
        packages = tomllib.loads(publication_config(config.read_text(), credits))["package"]
        body = next(p["git_release_body"] for p in packages if p["name"] == "bloq")
        self.assertEqual(body, "{{ changelog }}\n\n### Contributors\n\n- @contributor\n- @sam\n- Other Author")

    def test_unlinked_name_is_literal_and_required(self):
        self.assertEqual(author_credit(None, {"name": "- _{{x}}_"}, "a"),
                         "&#45; &#95;&#123;&#123;x&#125;&#125;&#95;")
        with self.assertRaisesRegex(ValueError, "Missing author"):
            author_credit(None, {"name": " "}, "a")

    def test_missing_release_template_stops_publication(self):
        with self.assertRaisesRegex(ValueError, "release body template"):
            publication_config("[workspace]", "credits")

    @patch("release_contributors.git", return_value="a\n")
    @patch("release_contributors.github_items")
    def test_bot_only_release_omits_the_section(self, items, _git):
        items.return_value = [{"sha": "a", "author": {"type": "Bot", "login": "automation[bot]"},
                               "commit": {"author": {}, "message": "chore: update"}}]
        self.assertEqual(contributors("v1.0.0", "head"), "")

    @patch("release_contributors.git", return_value="a\nb\n")
    @patch("release_contributors.github_items", return_value=[{"sha": "a"}])
    def test_incomplete_comparison_stops_publication(self, _items, _git):
        with self.assertRaisesRegex(ValueError, "release range"):
            contributors("v1.0.0", "head")


if __name__ == "__main__":
    unittest.main()
