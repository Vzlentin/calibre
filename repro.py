#!/usr/bin/env python3
"""Check and time calibre in Blood against calibre in Python, on M5.

    ./repro.py all              every step below, in order
    ./repro.py build            check, test, lint and compile the Blood code, and check its design
    ./repro.py fuzz             random small cases, both programs, every stage
    ./repro.py same             M5, both programs, every output value by value
    ./repro.py time             M5, alternating timed runs, written to results/
    ./repro.py censored         the calibrators for censored sales: random cases, then M5
    ./repro.py models           the forecasting models: random cases, against calibre with LightGBM
    ./repro.py accuracy         the boosted trees: accuracy on all of M5, then inventory cost on VN2
    ./repro.py conformal        the other calibrators and scores, seeds and steppers: random cases
    ./repro.py reconcile        the reconcilers, the combiners, AR1 and the bootstrap ensemble: random cases
    ./repro.py inventory        the policies, the settlement and the intervals: random cases, then VN2 from sales to cost

`build` needs `blood` 0.0.22. The other steps also need `uv` and a checkout of the Python calibre
that has `ExpWeights` and `RollingSplit` (`--calibre`), which is not public yet. It downloads the M5 files once.
`--keep K` takes every K-th series, so M5 fits a small machine: calibre needs 13 GB for all of it.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
M5_URL = "https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip"
M5_SHA256 = {
    "calendar.csv": "568d0fe5f41790142379698732908e4e57432c1c6396f3f59fb880a9c2b54231",
    "sales_train_evaluation.csv": "c21a519596680feb86f27a9e62f6c8b583f8be60c2c195f080ae8ca2990af2b7",
}
M5_SCORE_SHA256 = {
    "sales_test_evaluation.csv": "73773250dd7f7464f7a1bf3a54874dc7fc8cbb49885cd0bf1efe09bf48fd930d",
    "sell_prices.csv": "5c7cf045b1abbdc8d5007809c40b3682c5216075937f93e2cef01caddc4a30d9",
}
MODEL_EXTRAS = ("ml", "stats")
CASE_EXTRAS = ("bootstrap",)
PEAK_GB = {"python": 13.0, "blood": 3.2}
"""Peak memory of each program on all of M5. It scales with the number of series."""
WORKLOADS = {"gate": "Seasonal naive, bottom-up, 2 split calibrations", "ensemble": "2 models, ExpWeights, bottom-up, ACI"}


def text(*command: str, cwd: Path | None = None) -> str:
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


class Repro:
    def __init__(self, args: argparse.Namespace) -> None:
        self.keep, self.runs, self.cases = args.keep, args.runs, args.cases
        self.calibre, self.data, self.vn2 = (path.expanduser() for path in (args.calibre, args.data, args.vn2))
        self.force = args.force
        self.env = os.environ | {"PATH": f"{Path.home()}/.blood/bin:{os.environ['PATH']}"}
        if sys.platform == "linux":
            self.env.setdefault("BLOOD_CC", "clang-16")

    def run(self, *command: object, cwd: Path = HERE) -> None:
        subprocess.run([str(c) for c in command], cwd=cwd, env=self.env, check=True)

    def python(self, script: str, *args: object, extras: tuple[str, ...] = ()) -> list[str]:
        # The extras belong to a member of the workspace, so uv only takes them with all of its packages.
        wanted = ["--all-packages", *(word for extra in extras for word in ("--extra", extra))] if extras else []
        return ["uv", "run", "--project", str(self.calibre), "--frozen", *wanted, "python", str(HERE / "python" / script), *map(str, args)]

    def build(self) -> None:
        for step in ("check", "test", "lint"):
            self.run("blood", step)
        self.run(sys.executable, HERE / "python" / "lint.py")
        self.run("blood", "build", "m5.main", "-o", "./m5bench")
        self.run("blood", "build", "cases.main", "-o", "./casesbin")

    def fuzz(self) -> None:
        self.run(*self.python("fuzz.py", HERE / "casesbin", self.cases, time.time_ns() % 2**32))

    def fetch(self, files: dict[str, str] = M5_SHA256) -> None:
        """Download the M5 `files` unless they are there, and check what they hold."""
        self.data.mkdir(parents=True, exist_ok=True)
        if any(not (self.data / name).exists() for name in files):
            print(f"downloading M5 to {self.data}")
            with urllib.request.urlopen(M5_URL) as reply, zipfile.ZipFile(io.BytesIO(reply.read())) as archive:
                for name in files:
                    archive.extract(name, self.data)
        for name, want in files.items():
            if hashlib.sha256((self.data / name).read_bytes()).hexdigest() != want:
                sys.exit(f"{self.data / name} is not the M5 file of this benchmark")

    def program(self, name: str, dump: Path | None = None) -> list[str]:
        extra = [str(dump)] if dump else []
        if name == "python":
            return self.python("m5.py", self.data, self.keep, *extra)
        return [str(HERE / "m5bench"), str(self.data), str(self.keep), *extra]

    def censored(self) -> None:
        self.run("blood", "build", "cases.censored", "-o", "./censoredbin")
        self.run("blood", "build", "m5.censored", "-o", "./m5censored")
        self.run(*self.python("fuzz_censored.py", HERE / "censoredbin", self.cases, time.time_ns() % 2**32))
        self.fetch()
        # calibre needs minutes here, so the values are compared on a part of M5 and Blood is timed on all of it.
        with tempfile.TemporaryDirectory() as folder:
            outs = {name: Path(folder) / name for name in ("python", "blood")}
            for out in outs.values():
                out.mkdir()
            self.run(*self.python("m5_censored.py", self.data, 32, outs["python"]))
            self.run(HERE / "m5censored", self.data, 32, outs["blood"])
            self.run(*self.python("compare.py", outs["python"], outs["blood"]))
        self.run(HERE / "m5censored", self.data, 1)

    def models(self) -> None:
        self.run("blood", "build", "cases.models", "-o", "./modelsbin")
        self.run(*self.python("fuzz_models.py", HERE / "modelsbin", self.cases, time.time_ns() % 2**32, extras=MODEL_EXTRAS))

    def accuracy(self) -> None:
        self.run("blood", "build", "cases.models", "-o", "./modelsbin")
        self.fetch(M5_SHA256 | M5_SCORE_SHA256)
        self.run(*self.python("m5_accuracy.py", HERE / "modelsbin", self.data, extras=MODEL_EXTRAS))
        self.run(*self.python("vn2_cost.py", HERE / "modelsbin", self.vn2, self.calibre, extras=MODEL_EXTRAS))

    def random_cases(self, name: str, *data: Path) -> None:
        """Build `cases.NAME`, and compare it with calibre on the cases of `python/fuzz_NAME.py`."""
        self.run("blood", "build", f"cases.{name}", "-o", f"./{name}bin")
        self.run(*self.python(f"fuzz_{name}.py", HERE / f"{name}bin", *data, self.cases, time.time_ns() % 2**32, extras=CASE_EXTRAS))

    def conformal(self) -> None:
        self.random_cases("conformal")

    def reconcile(self) -> None:
        self.random_cases("reconcile")

    def inventory(self) -> None:
        self.random_cases("inventory", self.vn2)

    def check_memory(self, *names: str) -> None:
        need = max(PEAK_GB[name] for name in names) / self.keep + 0.3
        free = available_gb()
        if free is not None and free < need and not self.force:
            sys.exit(f"--keep {self.keep} needs {need:.1f} GB and {free:.1f} GB is free: use a larger --keep")

    def same(self) -> None:
        self.fetch()
        self.check_memory("python", "blood")
        with tempfile.TemporaryDirectory() as folder:
            outs = {name: Path(folder) / name for name in ("python", "blood")}
            for name, out in outs.items():
                out.mkdir()
                subprocess.run(self.program(name, out), env=self.env, check=True, stdout=subprocess.DEVNULL)
            self.run(*self.python("compare.py", outs["python"], outs["blood"]))

    def time(self) -> None:
        self.fetch()
        self.check_memory("python", "blood")
        if on_battery() and not self.force:
            sys.exit("this machine is on battery, so its speed is not stable: plug it in, or use --force")
        kinds = {"python": ("python", {}), "blood": ("blood", {}), "blood, 1 thread": ("blood", {"BLOOD_THREADS": "1"})}
        found: dict[str, list[dict]] = {kind: [] for kind in kinds}
        # Alternate, so that a busy moment does not fall on one program only.
        for i in range(self.runs):
            for kind, (name, env) in kinds.items():
                load = os.getloadavg()[0]
                done = subprocess.run(self.program(name), env=self.env | env, check=True, capture_output=True, text=True)
                found[kind].append(json.loads(done.stdout) | {"load_before": round(load, 2)})
                print(f"run {i + 1}/{self.runs}  {kind:16s} " + "  ".join(f"{w} {found[kind][-1][w]['total_s']:.3f} s" for w in WORKLOADS))
        where = self.write(found)
        print(f"\n{(where.with_suffix('.md')).read_text()}\nwritten to {where.relative_to(HERE)}")

    def write(self, found: dict[str, list[dict]]) -> Path:
        about = {
            "cpu": cpu_name(), "cores": os.cpu_count(), "system": platform.platform(), "keep": self.keep, "runs": self.runs,
            "nodes": found["blood"][0]["nodes"], "blood": text(str(Path.home() / ".blood/bin/blood"), "--version"),
            "date": time.strftime("%Y-%m-%d"),
        }
        folder = HERE / "results"
        folder.mkdir(exist_ok=True)
        path = folder / f"{slug(cpu_name())}-keep{self.keep}.json"
        path.write_text(json.dumps({"about": about, "runs": found}, indent=2) + "\n")
        path.with_suffix(".md").write_text(table(about, found))
        return path


def table(about: dict, found: dict[str, list[dict]]) -> str:
    """Median seconds of each stage, with the fastest and slowest total."""
    kinds = list(found)
    series = "all series" if about["keep"] == 1 else f"1 in {about['keep']} series"
    lines = [f"M5, {series}, {about['nodes']:,} nodes. {about['cpu']}, {about['cores']} cores. "
             f"Median of {about['runs']} alternating runs, in seconds.", ""]
    for workload, title in WORKLOADS.items():
        lines += [f"| {title} | " + " | ".join(kinds) + " | speed-up |", "|---|" + "---:|" * (len(kinds) + 1)]
        for stage in found["python"][0][workload]:
            values = {kind: [run[workload][stage] for run in found[kind]] for kind in kinds}
            middle = {kind: statistics.median(v) for kind, v in values.items()}
            last = stage == "total_s"
            name = "**total**" if last else stage.removesuffix("_s")
            cells = [f"{middle[k]:.3f}" + (f" ({min(values[k]):.2f} to {max(values[k]):.2f})" if last else "") for k in kinds]
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {middle['python'] / max(middle['blood'], 1e-3):.0f}x |")
        lines.append("")
    return "\n".join(lines)


def available_gb() -> float | None:
    """Memory that a new process can use, `None` where the system does not say."""
    try:
        fields = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    except FileNotFoundError:
        return None
    return int(fields["MemAvailable"].split()[0]) / 1e6


def on_battery() -> bool:
    if sys.platform == "darwin":
        return "Battery Power" in text("pmset", "-g", "batt")
    supplies = [p.read_text().strip() for p in Path("/sys/class/power_supply").glob("A*/online")]
    return bool(supplies) and "1" not in supplies


def cpu_name() -> str:
    if sys.platform == "darwin":
        return text("sysctl", "-n", "machdep.cpu.brand_string")
    names = [line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")]
    return names[0] if names else platform.machine()


def slug(name: str) -> str:
    return "-".join("".join(c if c.isalnum() else " " for c in name.lower()).split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("all", "build", "fuzz", "same", "time", "censored", "models", "accuracy", "conformal", "reconcile", "inventory"))
    parser.add_argument("--keep", type=int, default=8, help="take every KEEP-th series (default 8, 1 is all of M5)")
    parser.add_argument("--runs", type=int, default=5, help="timed runs of each program")
    parser.add_argument("--cases", type=int, default=1000, help="random cases of the fuzzer")
    parser.add_argument("--calibre", type=Path, default=Path(os.environ.get("CALIBRE_PYTHON", "~/Dev/calibre")),
                        help="checkout of the Python calibre (default $CALIBRE_PYTHON)")
    parser.add_argument("--data", type=Path, default=Path("~/data/m5"))
    parser.add_argument("--vn2", type=Path, default=Path("~/data/vn2"), help="folder with the VN2 files, as week_0_sales.csv")
    parser.add_argument("--force", action="store_true", help="run on battery or with little memory")
    args = parser.parse_args()
    if args.keep < 1 or args.runs < 1:
        parser.error("--keep and --runs must be at least 1")
    repro = Repro(args)
    for step in ("build", "fuzz", "same", "time") if args.step == "all" else (args.step,):
        print(f"\n== {step}", flush=True)
        getattr(repro, step)()


if __name__ == "__main__":
    main()
