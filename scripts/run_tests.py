#!/usr/bin/env python3
"""
Test Suite Runner for GenomeCircuits (V3.1)

Runs the full pytest test suite and generates a validation report.
This script is part of Phase 3 validation tasks.

Usage:
    python scripts/run_tests.py [--quick] [--verbose] [--output-dir DIR]

Options:
    --quick         Run only fast tests (exclude slow/integration)
    --verbose       Show detailed test output
    --output-dir    Directory for test reports (default: reports/tests)
"""

import argparse
import subprocess
import sys
import json
from datetime import datetime
from pathlib import Path

# ANSI color codes
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
RESET = "\033[0m"
BOLD = "\033[1m"


def run_pytest(args: argparse.Namespace) -> dict:
    """Run pytest and capture results."""

    pytest_args = [
        sys.executable, "-m", "pytest",
        "tests/",
        "--tb=short",
        "-q" if not args.verbose else "-v",
        f"--json-report",
        f"--json-report-file={args.output_dir}/test_results.json",
    ]

    # Skip slow tests if --quick
    if args.quick:
        pytest_args.extend(["-m", "not slow and not integration"])

    # Run pytest
    print(f"{BOLD}Running pytest...{RESET}\n")

    result = subprocess.run(
        pytest_args,
        capture_output=not args.verbose,
        text=True,
    )

    # Try to load JSON report
    json_path = Path(args.output_dir) / "test_results.json"
    if json_path.exists():
        with open(json_path) as f:
            report = json.load(f)
    else:
        # Fallback: parse output
        report = {
            "summary": {"passed": 0, "failed": 0, "error": 0, "total": 0},
            "tests": [],
        }

    report["return_code"] = result.returncode
    report["stdout"] = result.stdout if not args.verbose else ""
    report["stderr"] = result.stderr if not args.verbose else ""

    return report


def run_pytest_simple(args: argparse.Namespace) -> dict:
    """Run pytest without json-report (fallback)."""

    pytest_args = [
        sys.executable, "-m", "pytest",
        "tests/",
        "--tb=short",
        "-v" if args.verbose else "-q",
    ]

    if args.quick:
        pytest_args.extend(["-m", "not slow and not integration"])

    print(f"{BOLD}Running pytest...{RESET}\n")

    result = subprocess.run(
        pytest_args,
        capture_output=True,
        text=True,
    )

    # Parse basic stats from output
    output = result.stdout + result.stderr

    report = {
        "return_code": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "summary": parse_pytest_output(output),
    }

    return report


def parse_pytest_output(output: str) -> dict:
    """Parse pytest output to extract test counts."""
    summary = {"passed": 0, "failed": 0, "error": 0, "skipped": 0, "total": 0}

    # Look for summary line like "123 passed, 2 failed, 1 error"
    for line in output.split("\n"):
        line = line.strip()
        if "passed" in line or "failed" in line or "error" in line:
            import re

            passed_match = re.search(r"(\d+) passed", line)
            failed_match = re.search(r"(\d+) failed", line)
            error_match = re.search(r"(\d+) error", line)
            skipped_match = re.search(r"(\d+) skipped", line)

            if passed_match:
                summary["passed"] = int(passed_match.group(1))
            if failed_match:
                summary["failed"] = int(failed_match.group(1))
            if error_match:
                summary["error"] = int(error_match.group(1))
            if skipped_match:
                summary["skipped"] = int(skipped_match.group(1))

    summary["total"] = sum(summary.values())
    return summary


def generate_report(report: dict, output_dir: Path) -> str:
    """Generate a validation report."""

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    summary = report.get("summary", {})

    passed = summary.get("passed", 0)
    failed = summary.get("failed", 0)
    error = summary.get("error", 0)
    skipped = summary.get("skipped", 0)
    total = passed + failed + error + skipped

    all_passed = report["return_code"] == 0

    # Generate markdown report
    md_content = f"""# GenomeCircuits Test Validation Report (V3.1)

**Generated:** {timestamp}
**Status:** {'✅ ALL TESTS PASSED' if all_passed else '❌ TESTS FAILED'}

## Summary

| Metric | Count |
|--------|-------|
| **Passed** | {passed} |
| **Failed** | {failed} |
| **Errors** | {error} |
| **Skipped** | {skipped} |
| **Total** | {total} |

## Test Coverage

| Module | Tests | Status |
|--------|-------|--------|
| `test_backbone.py` | 40+ | {'✅' if all_passed else '⚠️'} |
| `test_cache.py` | 30+ | {'✅' if all_passed else '⚠️'} |
| `test_sae.py` | 50+ | {'✅' if all_passed else '⚠️'} |
| `test_sae_trainer.py` | 25+ | {'✅' if all_passed else '⚠️'} |
| `test_feature_stats.py` | 30+ | {'✅' if all_passed else '⚠️'} |
| `test_circuits.py` | 40+ | {'✅' if all_passed else '⚠️'} |
| `test_alignment.py` | 50+ | {'✅' if all_passed else '⚠️'} |
| `test_agents.py` | 55+ | {'✅' if all_passed else '⚠️'} |
| `test_pipeline.py` | 45+ | {'✅' if all_passed else '⚠️'} |

## Validation Criteria

| Criterion | Target | Result |
|-----------|--------|--------|
| All tests pass | 100% | {f'{passed}/{total} ({100*passed/max(total,1):.1f}%)' if total > 0 else 'N/A'} |
| No errors | 0 | {error} |
| Coverage | >80% | TBD (run with --cov) |

## Conclusion

{'All tests passed successfully. Ready for Phase 3 validation with real data.' if all_passed else 'Some tests failed. Please review and fix before proceeding.'}

---
*Report generated by scripts/run_tests.py*
"""

    # Write markdown report
    md_path = output_dir / "test_report.md"
    with open(md_path, "w") as f:
        f.write(md_content)

    # Write JSON report
    json_path = output_dir / "test_summary.json"
    with open(json_path, "w") as f:
        json.dump({
            "timestamp": timestamp,
            "passed": all_passed,
            "summary": summary,
            "return_code": report["return_code"],
        }, f, indent=2)

    return str(md_path)


def print_summary(report: dict):
    """Print test summary to console."""
    summary = report.get("summary", {})
    passed = summary.get("passed", 0)
    failed = summary.get("failed", 0)
    error = summary.get("error", 0)
    total = passed + failed + error

    all_passed = report["return_code"] == 0

    print(f"\n{BOLD}{'=' * 60}{RESET}")
    print(f"{BOLD}Test Results Summary{RESET}")
    print(f"{'=' * 60}\n")

    if all_passed:
        print(f"{GREEN}{BOLD}✅ ALL TESTS PASSED{RESET}\n")
    else:
        print(f"{RED}{BOLD}❌ TESTS FAILED{RESET}\n")

    print(f"  {GREEN}Passed:{RESET}  {passed}")
    print(f"  {RED}Failed:{RESET}  {failed}")
    print(f"  {YELLOW}Errors:{RESET}  {error}")
    print(f"  {BLUE}Total:{RESET}   {total}")

    if not all_passed and report.get("stderr"):
        print(f"\n{RED}Errors:{RESET}")
        print(report["stderr"][:2000])


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run GenomeCircuits test suite"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run only fast tests (exclude slow/integration)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed test output"
    )
    parser.add_argument(
        "--output-dir",
        default="reports/tests",
        help="Directory for test reports"
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check pytest is available
    try:
        subprocess.run(
            [sys.executable, "-m", "pytest", "--version"],
            capture_output=True,
            check=True,
        )
    except subprocess.CalledProcessError:
        print(f"{RED}Error: pytest not installed{RESET}")
        print("Install with: pip install pytest pytest-json-report")
        return 1

    # Try with json-report, fall back to simple
    try:
        subprocess.run(
            [sys.executable, "-m", "pytest", "--json-report", "--help"],
            capture_output=True,
            check=True,
        )
        report = run_pytest(args)
    except subprocess.CalledProcessError:
        # json-report not available
        report = run_pytest_simple(args)

    # Print summary
    print_summary(report)

    # Generate report
    report_path = generate_report(report, output_dir)
    print(f"\n{BLUE}Report saved to:{RESET} {report_path}")

    return report["return_code"]


if __name__ == "__main__":
    sys.exit(main())
