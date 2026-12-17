"""Single-version cohort for Ares and its providers.

`harmonia-coupling` 0.2.0 (aequitas 0.11) is not on crates.io yet. Until it is,
the lockfile may take it from the ryancinsight/harmonia git remote. Every
provider it shares with this workspace must still resolve once, from crates.io.
"""

import argparse
from pathlib import Path
import tomllib

REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"
HARMONIA_GIT = "git+https://github.com/ryancinsight/harmonia"
PACKAGE = "harmonia-coupling"
SINGLE = (
    "aequitas",
    "athena-core",
    "eunomia",
    "gaia-cartesian",
    "horae-time",
    "leto",
    "proteus-mat",
)
EXPECTED = {
    "aequitas": "0.11.0",
    "athena-core": "0.5.0",
    "eunomia": "0.13.6",
    "gaia-cartesian": "0.3.0",
    "horae-time": "0.7.0",
    "leto": "0.53.0",
    "proteus-mat": "0.5.0",
    "harmonia-coupling": "0.2.0",
}


def packages_named(packages, name):
    return [package for package in packages if package["name"] == name]


def registry_cohort(packages):
    cohort = {}
    for name in (PACKAGE, *SINGLE):
        matches = packages_named(packages, name)
        if len(matches) != 1:
            raise ValueError(f"{name} must resolve once; found {len(matches)} entries")
        (package,) = matches
        source = package.get("source", "")
        if name == PACKAGE:
            git = source.startswith(HARMONIA_GIT)
            registry = source == REGISTRY
            if not git and not registry:
                raise ValueError(f"{name} must come from crates.io or {HARMONIA_GIT}")
        elif source != REGISTRY:
            raise ValueError(f"{name} must come from crates.io")
        if package["version"] != EXPECTED[name]:
            raise ValueError(
                f"{name} resolved {package['version']}, expected {EXPECTED[name]}"
            )
        cohort[name] = package

    dependencies = {entry.split()[0] for entry in cohort[PACKAGE].get("dependencies", [])}
    required = {"aequitas", "athena-core", "eunomia", "horae-time"}
    if missing := required - dependencies:
        raise ValueError(f"{PACKAGE} is missing provider edges: {', '.join(sorted(missing))}")
    return cohort


def verify_duplicate_athena_core_is_rejected(packages, athena_core):
    duplicate = dict(athena_core, version="0.99.999")
    try:
        registry_cohort([*packages, duplicate])
    except ValueError as error:
        if str(error) != "athena-core must resolve once; found 2 entries":
            raise
    else:
        raise ValueError("the planted second Athena Core version passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lockfile", type=Path)
    args = parser.parse_args()

    try:
        with args.lockfile.open("rb") as lockfile:
            packages = tomllib.load(lockfile)["package"]
        cohort = registry_cohort(packages)
        verify_duplicate_athena_core_is_rejected(packages, cohort["athena-core"])
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(f"{args.lockfile}: {error}") from error

    for name, package in cohort.items():
        origin = "git" if str(package.get("source", "")).startswith("git+") else "crates.io"
        print(f"{name} {package['version']} ({origin})")
    print("Confirmed the guard rejects a planted second Athena Core version")


if __name__ == "__main__":
    main()
