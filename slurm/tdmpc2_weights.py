"""Fetch the official single-task TD-MPC2 weights used by the MPPI warm-start study.

Run python slurm/tdmpc2_weights.py --root /path/to/weights on a networked host.
Workers only call checkpoint_path, which verifies the local file without network I/O.
"""
import argparse
import fcntl
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

REVISION = "8fb2a82efb3bae96941da440128fe1332e4394fd"
BASE_URL = f"https://huggingface.co/nicklashansen/tdmpc2/resolve/{REVISION}/dmcontrol"
TASKS = ("dog-stand", "dog-walk", "dog-trot", "dog-run", "humanoid-stand", "humanoid-walk", "humanoid-run")
REPLICAS = (1, 2, 3)
# File sizes and LFS SHA-256 digests from the official model API at REVISION.
MANIFEST = {
    "dog-stand-1.pt": (32628514, "4032a06e6319a075730e700a96d4b6d9fd00eda3381b4ca37d68f84f8d95b7ba"),
    "dog-stand-2.pt": (32628514, "81444da888dd1d0ca6e9af41e473451517ecde72919ce01a0b888b7e15c65d62"),
    "dog-stand-3.pt": (32628514, "158d55963440b731eccf8fe62395a37ebb21a4c2dd25e97a2accbd03d9aedb84"),
    "dog-walk-1.pt": (32628450, "67dae7bab3785e40c7965b1204e6cbba374e27156ff46aaca896a5da25f86d40"),
    "dog-walk-2.pt": (32628450, "e950108b05bf405e204319af3c7419ae306176258046e872a0aa161d2fb3f8a0"),
    "dog-walk-3.pt": (32628450, "41e5555edfd9e319de02abe4a6194fcdd7f9f0b5c8ce212fb0355a37d2679926"),
    "dog-trot-1.pt": (32628450, "7d72935eda66ff3dbef276d3d44fad38c92b0b3f9daf0d95b20120d6814dbf6f"),
    "dog-trot-2.pt": (32628450, "3ec1019da7e15f5c271d0194b3d53500049c7f82fff02a6f916a4bf4763741c7"),
    "dog-trot-3.pt": (32628450, "62c6b2e771c40a3b96c52453879530cec73197a9270501b77774da6a0ad870ee"),
    "dog-run-1.pt": (32628386, "c5bc235f6aa605a0f4de99ae39848d9619b7a846527bd97152a5c3a39b249940"),
    "dog-run-2.pt": (32628386, "25e1453434aeba04e523b332f99d54e542772eb272565ef0cca241c60df4b491"),
    "dog-run-3.pt": (32628386, "348c9ce6f8c864a751ff5666443b216539e1d505ab77c8849df86621fd02e497"),
    "humanoid-stand-1.pt": (31981538, "ad12cd92843b88afd7119cfced3e3e15f3ed1a22568de137e74cdab4ff80fe1c"),
    "humanoid-stand-2.pt": (31981538, "b02dc4531cbe07bb26e8226132a194e6ac2d3a93a9045f3a1ebe7d927fc50746"),
    "humanoid-stand-3.pt": (31981538, "0fc02a627fa7ffe278badaeb87586c0a16d3a26d12c3fcd1667d99345e10186e"),
    "humanoid-walk-1.pt": (31981474, "209a5342639e0d3bb9751251b314dfaed06fff60ee03f1b89728ab24ca0a5f5c"),
    "humanoid-walk-2.pt": (31981474, "580ef75835079156351251da7abe891583061fe1666a0913c3502180af43aa93"),
    "humanoid-walk-3.pt": (31981474, "efc70323d60b08a09cce4bc36881101456c80d28e376407bdf33d78ea884c659"),
    "humanoid-run-1.pt": (31981410, "57f2c7e509d9efb677ae3f150e3e162c8f1a44ce2dfd34b7f4eb04a489e05c20"),
    "humanoid-run-2.pt": (31981410, "7f6514a9519cbaec6f52f1319446fc74f74b1cda000ccf60026ce1663cd83db3"),
    "humanoid-run-3.pt": (31981410, "c262c177d9b748ef4f56397e334b8424cb0a1446c723f7b84526c09a8e106ffa"),
}


def _path(root, task, replica):
    if task not in TASKS or type(replica) is not int or replica not in REPLICAS:
        raise ValueError(f"Unknown TD-MPC2 checkpoint: {task!r}, replica {replica!r}")
    return Path(root) / f"{task}-{replica}.pt"


def _verify(path, expected):
    size, sha = expected
    if path.stat().st_size != size:
        raise ValueError(f"Incorrect byte count for {path}, expected {size}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != sha:
        raise ValueError(f"SHA-256 mismatch for {path}")


def checkpoint_path(root: str | Path, task: str, replica: int) -> Path:
    """Return a verified local path. Never download during model evaluation."""
    path = _path(root, task, replica)
    _verify(path, MANIFEST[path.name])
    return path


def _fetch(path, output, size):
    offset = output.tell()
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = Request(f"{BASE_URL}/{path.name}", headers=headers)
    with urlopen(request, timeout=90) as response:
        if response.status == 200:
            # Some servers ignore Range and send the entire object.
            output.seek(0)
            output.truncate()
        elif response.status != 206 or response.headers.get("Content-Range") != (
            f"bytes {offset}-{size - 1}/{size}"
        ):
            raise OSError(f"Unexpected response to download of {path.name}")
        while chunk := response.read(1024 * 1024):
            if output.tell() + len(chunk) > size:
                raise ValueError(f"Download exceeds expected size for {path.name}")
            output.write(chunk)
        if output.tell() < size:
            raise OSError(f"Incomplete download of {path.name}, rerun to resume")


def download(root: str | Path, task: str, replica: int) -> Path:
    """Resume a partial file and publish it only after checking the pinned digest."""
    path = _path(root, task, replica)
    if path.exists():
        return checkpoint_path(root, task, replica)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".pt.part")
    expected = MANIFEST[path.name]
    with partial.open("ab") as output:
        fcntl.flock(output, fcntl.LOCK_EX)
        if path.exists():  # Another invocation may have completed while we waited.
            return checkpoint_path(root, task, replica)
        output.seek(0, 2)
        if output.tell() < expected[0]:
            _fetch(path, output, expected[0])
            output.flush()
        try:
            _verify(partial, expected)
        except ValueError:
            # An invalid partial cannot be resumed. Preserve existing final files.
            output.truncate(0)
            raise
        partial.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Directory for the .pt files")
    parser.add_argument("--task", choices=TASKS, help="Select one task (default: all)")
    parser.add_argument("--replica", type=int, choices=REPLICAS, help="Select one replica (default: all)")
    parser.add_argument("--verify-only", action="store_true", help="Only check existing files")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    tasks = [args.task] if args.task else TASKS
    replicas = [args.replica] if args.replica else REPLICAS
    action = checkpoint_path if args.verify_only else download
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(action, args.root, task, replica) for task in tasks for replica in replicas]
        for job in jobs:
            print(f"Verified {job.result()}", flush=True)


if __name__ == "__main__":
    main()
