"""Download, verify and unpack the official 10,077-pair LEVIR-MCI release."""

import hashlib
import subprocess
import zipfile

from utils.paths import stage

DIGEST = "8f7d52298fa3ca32aec983e84addef80f61ad7d981c0ff97a92c5880c4b83e9d"
FILE = "datasets/lcybuaa/LEVIR-MCI/resolve/main/LEVIR-MCI-dataset.zip?download=true"


def verified(path):
    if not path.exists() or path.stat().st_size != 2771943190:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == DIGEST


def prepare():
    root = stage("grounding") / "data"
    root.mkdir(exist_ok=True)
    archive = root / "levir.zip"
    if not verified(archive):
        part = root / "official.download"
        for host in ("huggingface.co",):
            if part.exists() and part.stat().st_size >= 2771943190 and not verified(part):
                part.unlink()
            if not verified(part):
                subprocess.run(
                    [
                        "curl",
                        "-fL",
                        "-C",
                        "-",
                        "--retry",
                        "2",
                        "--connect-timeout",
                        "15",
                        "--max-time",
                        "5400",
                        "-o",
                        str(part),
                        "https://" + host + "/" + FILE,
                    ],
                    check=False,
                )
            if verified(part):
                part.replace(archive)
                break
        else:
            raise RuntimeError("Official LEVIR-MCI archive did not pass SHA-256 verification.")
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            target = (root / entry.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(entry.filename)
            if not entry.is_dir() and (
                not target.is_file() or target.stat().st_size != entry.file_size
            ):
                z.extract(entry, root)
    print("LEVIR-MCI archive and extracted inventory verified.", flush=True)


if __name__ == "__main__":
    prepare()
