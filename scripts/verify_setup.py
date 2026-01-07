#!/usr/bin/env python3
"""
Environment Setup Verification Script
Checks that all dependencies are properly installed.
"""

import sys
import subprocess
from typing import List, Tuple

# ANSI color codes
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
RESET = "\033[0m"
BOLD = "\033[1m"


def check_python_version() -> Tuple[bool, str]:
    """Check Python version is >= 3.9"""
    version = sys.version_info
    if version.major == 3 and version.minor >= 9:
        return True, f"Python {version.major}.{version.minor}.{version.micro}"
    return False, f"Python {version.major}.{version.minor}.{version.micro} (< 3.9)"


def check_import(module_name: str, package_name: str = None) -> Tuple[bool, str]:
    """Check if a module can be imported"""
    if package_name is None:
        package_name = module_name

    try:
        mod = __import__(module_name)
        version = getattr(mod, "__version__", "unknown")
        return True, f"{package_name} {version}"
    except ImportError:
        return False, f"{package_name} not installed"


def check_cuda() -> Tuple[bool, str]:
    """Check CUDA availability"""
    try:
        import torch
        if torch.cuda.is_available():
            return True, f"CUDA {torch.version.cuda} ({torch.cuda.device_count()} GPU(s))"
        return False, "CUDA not available (CPU only)"
    except ImportError:
        return False, "torch not installed"


def check_pip() -> Tuple[bool, str]:
    """Check pip is available"""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "--version"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            version = result.stdout.strip().split()[1]
            return True, f"pip {version}"
        return False, "pip not working"
    except Exception as e:
        return False, f"pip error: {str(e)}"


def check_genomecircuits() -> Tuple[bool, str]:
    """Check GenomeCircuits can be imported"""
    try:
        import genomecircuits
        # Try importing key components
        from genomecircuits.models import DNABackbone, SparseAutoencoder
        from genomecircuits.circuits import CircuitDiscovery
        return True, "GenomeCircuits installed"
    except ImportError as e:
        return False, f"GenomeCircuits import error: {str(e)}"


def print_section(title: str):
    """Print a section header"""
    print(f"\n{BOLD}{BLUE}{'=' * 60}{RESET}")
    print(f"{BOLD}{BLUE}{title:^60}{RESET}")
    print(f"{BOLD}{BLUE}{'=' * 60}{RESET}\n")


def print_check(name: str, passed: bool, message: str):
    """Print a check result"""
    status = f"{GREEN}✓{RESET}" if passed else f"{RED}✗{RESET}"
    print(f"{status} {name:30} {message}")


def main():
    """Run all verification checks"""
    print(f"\n{BOLD}GenomeCircuits Environment Verification{RESET}")
    print(f"{'=' * 60}\n")

    all_passed = True
    warnings = []

    # Core checks
    print_section("Core Environment")

    checks = [
        ("Python Version", check_python_version()),
        ("pip", check_pip()),
    ]

    for name, (passed, msg) in checks:
        print_check(name, passed, msg)
        all_passed = all_passed and passed

    # Core dependencies
    print_section("Core Dependencies")

    core_deps = [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("einops", "einops"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
        ("scikit-learn", "sklearn"),
        ("pyyaml", "yaml"),
        ("tqdm", "tqdm"),
        ("h5py", "h5py"),
        ("biopython", "Bio"),
    ]

    for package, module in core_deps:
        passed, msg = check_import(module, package)
        print_check(package, passed, msg)
        all_passed = all_passed and passed

    # Optional dependencies
    print_section("Optional Dependencies")

    optional_deps = [
        ("wandb", "wandb"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("plotly", "plotly"),
        ("pytest", "pytest"),
        ("jupyter", "jupyter"),
    ]

    for package, module in optional_deps:
        passed, msg = check_import(module, package)
        status = "installed" if passed else "not installed (optional)"
        print_check(package, True, status)  # Don't fail on optional
        if not passed:
            warnings.append(f"{package} not installed (optional)")

    # Hardware
    print_section("Hardware")

    cuda_passed, cuda_msg = check_cuda()
    print_check("CUDA/GPU", True, cuda_msg)  # Don't fail if no GPU
    if not cuda_passed:
        warnings.append("No GPU available - training will be slow")

    # GenomeCircuits
    print_section("GenomeCircuits")

    gc_passed, gc_msg = check_genomecircuits()
    print_check("GenomeCircuits", gc_passed, gc_msg)
    all_passed = all_passed and gc_passed

    # Summary
    print_section("Summary")

    if all_passed:
        print(f"{GREEN}{BOLD}✓ All required checks passed!{RESET}\n")
        print("You can proceed with Phase 3 tasks.")

        if warnings:
            print(f"\n{YELLOW}Warnings:{RESET}")
            for warning in warnings:
                print(f"  {YELLOW}•{RESET} {warning}")
    else:
        print(f"{RED}{BOLD}✗ Some required checks failed!{RESET}\n")
        print("Please follow setup instructions in ENVIRONMENT_SETUP.md")
        print("\nQuick fix:")
        print(f"  {BLUE}1.{RESET} Install pip: sudo apt install python3-pip")
        print(f"  {BLUE}2.{RESET} Create venv: python3 -m venv venv")
        print(f"  {BLUE}3.{RESET} Activate: source venv/bin/activate")
        print(f"  {BLUE}4.{RESET} Install: pip install -e '.[dev,notebooks]'")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
