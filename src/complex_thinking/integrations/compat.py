"""Probe which optional ecosystem libraries are importable and report versions.

Status meanings:
- integrated: tested in this repository with runnable code and tests
- experimental: working code exists but coverage is smaller
- documented-only: described in docs/FRAMEWORK_COMPATIBILITY.md but not installable or not tested here
"""

import importlib
import importlib.metadata
import platform
import sys

ECOSYSTEM = {
    "numpy": {
        "extra": None,
        "import_name": "numpy",
        "status": "integrated",
        "license": "BSD-3-Clause",
        "docs": "https://numpy.org/doc/",
    },
    "scikit-learn": {
        "extra": None,
        "import_name": "sklearn",
        "status": "integrated",
        "license": "BSD-3-Clause",
        "docs": "https://scikit-learn.org/stable/",
    },
    "torch": {
        "extra": None,
        "import_name": "torch",
        "status": "integrated",
        "license": "BSD-3-Clause",
        "docs": "https://pytorch.org/docs/",
    },
    "cirq": {
        "extra": "quantum",
        "import_name": "cirq",
        "status": "integrated",
        "license": "Apache-2.0",
        "docs": "https://quantumai.google/cirq",
    },
    "stim": {
        "extra": "quantum",
        "import_name": "stim",
        "status": "integrated",
        "license": "Apache-2.0",
        "docs": "https://github.com/quantumlib/Stim",
    },
    "openfermion": {
        "extra": "quantum",
        "import_name": "openfermion",
        "status": "integrated",
        "license": "Apache-2.0",
        "docs": "https://quantumai.google/openfermion",
    },
    "qsim-cirq": {
        "extra": None,
        "import_name": "qsimcirq",
        "status": "documented-only",
        "license": "Apache-2.0",
        "docs": "https://quantumai.google/qsim",
    },
    "tensorflow": {
        "extra": "tensorflow",
        "import_name": "tensorflow",
        "status": "integrated",
        "license": "Apache-2.0",
        "docs": "https://www.tensorflow.org/",
    },
    "tensorflow-quantum": {
        "extra": "tensorflow-quantum",
        "import_name": "tensorflow_quantum",
        "status": "experimental",
        "license": "Apache-2.0",
        "docs": "https://www.tensorflow.org/quantum",
    },
    "jax": {
        "extra": "jax",
        "import_name": "jax",
        "status": "integrated",
        "license": "Apache-2.0",
        "docs": "https://jax.readthedocs.io/",
    },
    "pennylane": {
        "extra": "pennylane",
        "import_name": "pennylane",
        "status": "integrated",
        "license": "Apache-2.0",
        "docs": "https://docs.pennylane.ai/",
    },
    "qutip": {
        "extra": "qutip",
        "import_name": "qutip",
        "status": "documented-only",
        "license": "BSD-3-Clause",
        "docs": "https://qutip.org/",
    },
    "cupy": {
        "extra": "cupy",
        "import_name": "cupy",
        "status": "documented-only",
        "license": "MIT",
        "docs": "https://cupy.dev/",
    },
}


def probe(name: str) -> dict:
    entry = ECOSYSTEM[name]
    try:
        module = importlib.import_module(entry["import_name"])
        version = getattr(module, "__version__", None) or importlib.metadata.version(name)
        return {"library": name, "available": True, "version": version, **entry}
    except (ImportError, importlib.metadata.PackageNotFoundError):
        return {"library": name, "available": False, "version": None, **entry}


def ecosystem_report() -> dict:
    environment = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    libraries = [probe(name) for name in sorted(ECOSYSTEM)]
    return {"environment": environment, "libraries": libraries}


def format_report(report: dict) -> str:
    lines = [
        f"Python {report['environment']['python']} on {report['environment']['platform']}",
        "",
        f"{'library':<22} {'status':<16} {'available':<10} version",
        "-" * 70,
    ]
    for entry in report["libraries"]:
        available = "yes" if entry["available"] else "no"
        version = entry["version"] or "-"
        lines.append(
            f"{entry['library']:<22} {entry['status']:<16} {available:<10} {version}"
        )
    return "\n".join(lines)
