"""Readiness gate. Prints READY only if the test set is frozen, committed, pushed and audited.

Usage:  python scripts/check_ready.py
Training and final evaluation call check_ready() and refuse to start when BLOCKED.
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.checks import sha256_file  # noqa: E402
from src.data import ROOT, load_yaml, read_csv  # noqa: E402

TEST_REL = "data/test/test.csv"


def git(*args):
    """Run a git command in the repo root; return (exit code, stdout stripped)."""
    proc = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return proc.returncode, proc.stdout.strip()


def check_ready(write_record=True):
    """Return (ready: bool, reasons: list[str], info: dict). Each reason is one blocker."""
    paths = load_yaml("configs/data.yaml")["paths"]
    min_rows = load_yaml("configs/data.yaml")["audit"]["min_test_rows"]
    reasons, info = [], {}
    test_path = ROOT / paths["test"]
    manifest_path = ROOT / paths["test_manifest"]

    if not test_path.exists():
        return False, [f"{TEST_REL} does not exist (owner must add the hand-labeled test set)"], info
    info["test_sha256"] = sha256_file(test_path)

    if not manifest_path.exists():
        reasons.append("test manifest missing: owner must run `python scripts/freeze_test.py`")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("sha256") != info["test_sha256"]:
            reasons.append("test.csv checksum differs from test_manifest.json (file changed after freezing)")

    df = read_csv(paths["test"])
    if len(df) < min_rows:
        reasons.append(f"test set has {len(df)} rows, need >= {min_rows}")
    langs = set(df["language"]) if "language" in df.columns else set()
    for lang in ("ru", "kz"):
        if lang not in langs:
            reasons.append(f"no '{lang}' reviews in the test set")

    code, _ = git("rev-parse", "--git-dir")
    if code != 0:
        reasons.append("not a git repository")
    else:
        code, _ = git("ls-files", "--error-unmatch", TEST_REL)
        if code != 0:
            reasons.append("test.csv is not tracked by git (git add + commit it)")
        else:
            code, _ = git("diff", "--quiet", "HEAD", "--", TEST_REL)
            if code != 0:
                reasons.append("test.csv has uncommitted changes")
            _, commit = git("log", "-1", "--format=%H", "--", TEST_REL)
            info["test_commit"] = commit
            _, remote = git("branch", "-r", "--contains", commit)
            if not remote:
                reasons.append(f"commit {commit[:10]} with test.csv is not on any remote branch (git push)")
            info["remote_branches"] = remote.split()

    audit_path = ROOT / paths["audit_dir"] / "audit.json"
    if not audit_path.exists():
        reasons.append("no audit: run `python scripts/audit.py`")
    else:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("test_sha256") != info["test_sha256"]:
            reasons.append("audit.json was made for a different test.csv; re-run scripts/audit.py")
        failed = [c["name"] for c in audit.get("checks", []) if c["status"] == "FAIL"]
        if failed:
            reasons.append("audit has FAIL checks: " + ", ".join(failed))

    ready = not reasons
    if ready and write_record:
        record = dict(info, checked_at=datetime.now(timezone.utc).isoformat())
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results/test_commit.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return ready, reasons, info


def main():
    """Print READY or BLOCKED with every reason; exit code 0 / 1."""
    ready, reasons, _ = check_ready()
    if ready:
        print("READY")
        return 0
    print("BLOCKED")
    for r in reasons:
        print(f"  - {r}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
