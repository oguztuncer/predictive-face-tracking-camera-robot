"""Windows pull-only mirror for closed segments. Safe to resume with the same run ID."""
import argparse
import hashlib
import io
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import time

BASE = Path(__file__).resolve().parent / "datasets" / "natural"
REMOTE = "predictive-face-tracking-camera-robot/datasets/natural/"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6",
       "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2", "camera-robot.example.invalid"]
FILES = r"metadata\.json|summary\.json|measurements\.csv|frames/frame_[0-9]+\.jpg"


def fetch(folder, cmd):
    return subprocess.check_output(SSH + ["cd " + REMOTE + folder + " && " + cmd], timeout=180)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def store(path, data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Transport SHA256 mismatch: {path}")
    if not path.exists():
        temp = path.with_name(path.name + ".partial")
        temp.write_bytes(data)
        # On Windows rename fails if another process created the destination.
        temp.rename(path)
    if digest(path) != expected:
        raise ValueError(f"Disk SHA256 mismatch: {path}")


def mirror(folder, dest, final=False):
    names = "run.json recording.log" if final else "metadata.json summary.json measurements.csv frames"
    sources = names if final else names + "/*.jpg"
    # Empty interrupted sessions may have no JPEGs.
    cmd = "sha256sum " + sources if final else (
        "sha256sum metadata.json summary.json measurements.csv && "
        "find frames -type f -exec sha256sum {} +")
    lines = fetch(folder, cmd).decode("ascii").splitlines()
    expected = {}
    for line in lines:
        key = line[66:]
        if not re.fullmatch(r"run\.json|recording\.log" if final else FILES, key):
            raise ValueError("Unexpected file in manifest")
        expected[key] = line[:64]
    required = set(names.split()) - {"frames"}
    if not required <= expected.keys():
        raise ValueError("Incomplete manifest")
    dest.mkdir(exist_ok=True)
    if not final:
        (dest / "frames").mkdir(exist_ok=True)
    if shutil.disk_usage(dest).free < 1024**3:
        raise OSError("Low Windows disk space, originals remain on Pi")
    archive = fetch(folder, "tar -cf - " + names)
    seen = set()
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        for item in tar:
            if item.isdir():
                continue
            key = item.name
            if not item.isfile() or key not in expected or key in seen:
                raise ValueError("Unexpected archive entry")
            store(dest / key, tar.extractfile(item).read(), expected[key])
            seen.add(key)
    if seen != expected.keys():
        raise ValueError("Missing archive entries")
    if not final:
        summary = json.loads((dest / "summary.json").read_bytes())
        if summary["images_saved"] != len(seen) - 3:
            raise ValueError("Unexpected JPEG count")
    manifest = ("\n".join(sorted(lines)) + "\n").encode("ascii")
    path = dest.parent / (dest.name + ".sha256") if not final else dest / "run.sha256"
    store(path, manifest, hashlib.sha256(manifest).hexdigest())
    logging.info("SHA256 OK %s %d files", folder, len(seen))
    return len(seen)


def watch(name):
    root = BASE / name
    root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(root / "transfer.log"), logging.StreamHandler()])
    done = {}
    failures = 0
    while True:
        try:
            state = json.loads(fetch(name, "cat run.json"))
            if state["recording_run_id"] != name:
                raise ValueError("Wrong run")
            logging.info("%s frames=%s closed=%s cpu=%s free_mib=%s wlan0=%s retries=%s",
                         state["status"], state.get("frames"), len(state["segments"]),
                         state.get("cpu_c"), state.get("free_mib"), state.get("wlan0"), state["retries"])
            for part in state["segments"]:
                sid = part["session_id"]
                if not re.fullmatch("session_[0-9a-f]{32}", sid):
                    raise ValueError("Unexpected session ID")
                if sid not in done:
                    done[sid] = mirror(name + "/" + sid, root / sid)
            if state["status"] in ("duration", "user_stop", "error"):
                count = mirror(name, root, final=True)
                logging.info("Verified %d files, run status=%s error=%s",
                             sum(done.values()) + count, state["status"], state["error"])
                return
            failures = 0
        except (subprocess.SubprocessError, OSError, ValueError, tarfile.TarError):
            logging.exception("Transfer paused, source retained")
            failures += 1
            if failures >= 3:
                raise
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    arg = parser.parse_args().run_id
    if not re.fullmatch("run_[0-9a-f]{32}", arg):
        parser.error("Invalid run id")
    watch(arg)
