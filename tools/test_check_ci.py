"""Check CI routing and the required aggregate status together."""

import json
import unittest

from check_ci import failures, select_suites


class CheckCiTests(unittest.TestCase):
    def test_selected_jobs_and_pr_approval_are_required(self):
        rust = ["ci-rust-check", "ci-test-core", "ci-test-editor", "ci-doctests", "msrv"]
        for event, paths, checks, required in [
            ("pull_request", "", [], ""),
            ("pull_request", "rust doctests", rust, "approve checks"),
            ("pull_request", "windows web", [], "approve windows site"),
            ("push", "doctests python", ["doc-test"], "checks site"),
            ("workflow_dispatch", "", rust, "checks windows site packages"),
        ]:
            with self.subTest(event=event, paths=paths):
                selected = select_suites(paths.split(), event)
                self.assertEqual(json.loads(selected["checks"]), checks)
                for step in ("web", "python"):
                    self.assertEqual(json.loads(selected[step]), step in paths or event == "workflow_dispatch")
                jobs = {"quick": {"outputs": selected, "result": "success"}}
                for job in ("approve", "checks", "windows", "site", "packages"):
                    jobs[job] = {"result": "success" if job in required.split() else "skipped"}
                self.assertEqual(failures(jobs, event), [])
                for job in ["quick", *required.split()]:
                    jobs[job]["result"] = "skipped"
                    self.assertTrue(failures(jobs, event), job)
                    jobs[job]["result"] = "success"
                # The site job can succeed even when a missing output skips a step.
                del selected["web"]
                self.assertTrue(failures(jobs, event))


if __name__ == "__main__":
    unittest.main()
