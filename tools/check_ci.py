"""Select CI suites and require each selected job, including PR approval, to succeed."""

import json
import os
import sys


def select_suites(changes, event):
    """Translate paths-filter's matching groups to GitHub job outputs."""
    if event == "workflow_dispatch":
        changes = {"rust", "windows", "web", "python", "packages"}
    checks = []
    if "rust" in changes:
        checks = ["ci-rust-check", "ci-test-core", "ci-test-editor", "ci-doctests", "msrv"]
    elif "doctests" in changes:
        checks = ["doc-test"]
    suites = {
        "checks": checks,
        "windows": "windows" in changes,
        "web": "web" in changes,
        "python": "python" in changes,
        "packages": "packages" in changes,
    }
    suites["site"] = suites["web"] or suites["python"]
    suites["heavy"] = any(suites.values())
    return {name: json.dumps(value) for name, value in suites.items()}


def failures(jobs, event):
    quick = jobs["quick"]
    if quick["result"] != "success":
        return [f"quick: expected success, got {quick['result']}"]
    selected = quick["outputs"]
    # A missing job output must not silently turn a required suite into a skip.
    missing = [name for name in select_suites([], event) if not selected.get(name)]
    if missing:
        return [f"Missing suite selection: {', '.join(missing)}"]
    required = {
        "approve": event == "pull_request" and selected["heavy"] == "true",
        "checks": bool(json.loads(selected["checks"])),
        "windows": selected["windows"] == "true",
        "site": selected["site"] == "true",
        "packages": selected["packages"] == "true",
    }
    errors = []
    for name, needed in required.items():
        result = jobs[name]["result"]
        expected = "success" if needed else "skipped"
        if result != expected:
            errors.append(f"{name}: expected {expected}, got {result}")
    return errors


if __name__ == "__main__":
    if sys.argv[1:] == ["--select"]:
        event = os.environ["GITHUB_EVENT_NAME"]
        changes = [] if event == "workflow_dispatch" else json.loads(os.environ["CI_CHANGES"])
        for name, value in select_suites(changes, event).items():
            print(f"{name}={value}")
        sys.exit()
    errors = failures(json.loads(os.environ["CI_RESULTS"]), os.environ["CI_EVENT"])
    if errors:
        raise SystemExit("\n".join(errors))
    print("All selected CI checks passed.")
