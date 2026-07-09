"""
Standalone checker for the 5 custom test cases (c1-c5) in this tests/ folder.

Unlike test_kmeans_pp.py, this script does NOT build the extension itself -
it just runs your project's kmeans_pp.py as-is (using whatever mykmeanssp.so
is currently sitting next to it), so build first if you haven't:

    python3 setup.py build_ext --inplace

Then run the checker from the project root:

    python3 tests/run_custom_tests.py

Each case prints PASS/FAIL with a diff on failure. Exits 0 if all 5 pass,
1 otherwise.

Centroid values are compared with a small numeric tolerance (1e-4) instead
of exact string match, since floating-point summation order can legitimately
flip the last printed digit of a centroid by 1 without indicating a bug
(see test_kmeans_pp.py's docstring for the full explanation). The K-means++
initial index line is always compared exactly, since it's integer data.
"""
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent

TOLERANCE = 1e-4

# (name, cli_args, expected_output_file)
CASES = [
    (
        "c1_easy_2_clusters",
        ["2", "200", "0.0001", "tests/input_c1_db_1.txt", "tests/input_c1_db_2.txt"],
        "output_c1.txt",
    ),
    (
        "c2_moderate_5d",
        ["4", "300", "0.01", "tests/input_c2_db_1.txt", "tests/input_c2_db_2.txt"],
        "output_c2.txt",
    ),
    (
        "c3_k_equals_n_minus_1",
        ["4", "50", "0", "tests/input_c3_db_1.txt", "tests/input_c3_db_2.txt"],
        "output_c3.txt",
    ),
    (
        "c4_iter_lower_bound",
        ["2", "2", "0.5", "tests/input_c4_db_1.txt", "tests/input_c4_db_2.txt"],
        "output_c4.txt",
    ),
    (
        "c5_default_k_plus_blank_line",
        ["150", "0.001", "tests/input_c5_db_1.txt", "tests/input_c5_db_2.txt"],
        "output_c5.txt",
    ),
]


def parse_output(text):
    lines = [l for l in text.strip("\n").split("\n") if l != ""]
    if not lines:
        return None, []
    indices_line = lines[0]
    centroid_rows = [[float(x) for x in l.split(",")] for l in lines[1:]]
    return indices_line, centroid_rows


def run_case(name, args, expected_file):
    proc = subprocess.run(
        [sys.executable, "kmeans_pp.py", *args],
        cwd=str(PROJECT_DIR),
        capture_output=True,
        text=True,
        timeout=120,
    )

    if proc.returncode != 0:
        print(f"[FAIL] {name}: exit code {proc.returncode}")
        print(f"       stdout: {proc.stdout.strip()!r}")
        print(f"       stderr: {proc.stderr.strip()!r}")
        return False

    expected_text = (TESTS_DIR / expected_file).read_text()
    try:
        got_indices, got_centroids = parse_output(proc.stdout)
        exp_indices, exp_centroids = parse_output(expected_text)
    except ValueError as e:
        print(f"[FAIL] {name}: could not parse output as numbers ({e})")
        print(f"       got stdout:\n{proc.stdout}")
        return False

    problems = []

    if got_indices != exp_indices:
        problems.append(f"indices line differs: got {got_indices!r}, expected {exp_indices!r}")

    if len(got_centroids) != len(exp_centroids):
        problems.append(
            f"wrong number of centroid lines: got {len(got_centroids)}, expected {len(exp_centroids)}"
        )
    else:
        for i, (got_row, exp_row) in enumerate(zip(got_centroids, exp_centroids)):
            if len(got_row) != len(exp_row):
                problems.append(f"centroid {i}: wrong dimension ({len(got_row)} vs {len(exp_row)})")
                continue
            for j, (g, e) in enumerate(zip(got_row, exp_row)):
                diff = abs(g - e)
                if diff > TOLERANCE:
                    problems.append(
                        f"centroid {i}, coord {j}: got {g}, expected {e} (diff {diff:.6f} > {TOLERANCE})"
                    )

    if problems:
        print(f"[FAIL] {name}")
        for p in problems:
            print(f"       - {p}")
        print(f"       full got stdout:\n{proc.stdout}")
        return False

    print(f"[PASS] {name}")
    return True


def main():
    kmeans_pp = PROJECT_DIR / "kmeans_pp.py"
    if not kmeans_pp.exists():
        print(f"ERROR: {kmeans_pp} not found - nothing to test.")
        sys.exit(1)

    so_files = list(PROJECT_DIR.glob("mykmeanssp*.so")) + list(PROJECT_DIR.glob("mykmeanssp*.pyd"))
    if not so_files:
        print(
            "WARNING: no built mykmeanssp extension found next to kmeans_pp.py.\n"
            "         Build it first with: python3 setup.py build_ext --inplace\n"
        )

    results = [run_case(name, args, expected_file) for name, args, expected_file in CASES]

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} custom tests passed")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
