"""Download one public cBioPortal mRNA expression matrix per local TCGA study."""

import argparse
import csv
import gzip
import hashlib
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import chain
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from time import sleep

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from definitions import CBIO_MUTATION_STUDIES, DATA_P


REPOSITORY = "cBioPortal/datahub"
GITHUB_API = f"https://api.github.com/repos/{REPOSITORY}"
RAW = f"https://raw.githubusercontent.com/{REPOSITORY}"
MEDIA = f"https://media.githubusercontent.com/media/{REPOSITORY}"
TIMEOUT = (15, 90)
CHUNK_SIZE = 1024 * 1024
LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"

# Prefer continuous RNA-seq abundance, then raw counts or microarray intensity.
# Download one matrix per study and leave reference-normal and z-score matrices out.
FORMATS = {
    "data_mrna_seq_tpm.txt": "RNA-seq TPM",
    "data_mrna_seq_v2_rsem.txt": "RNA-seq RSEM",
    "data_mrna_seq_fpkm.txt": "RNA-seq FPKM or FPKM-UQ",
    "data_mrna_seq_rpkm.txt": "RNA-seq RPKM",
    "data_mrnaseq_rsem_raw_data.txt": "RNA-seq RSEM counts",
    "data_mrna_seq_read_counts.txt": "RNA-seq read counts",
    "data_mrna_agilent_microarray.txt": "Agilent microarray",
    "data_mrna_affymetrix_microarray.txt": "Affymetrix microarray",
}
PRIORITY = {name: index for index, name in enumerate(FORMATS)}
MANIFEST_COLUMNS = [
    "study_id", "status", "format", "file", "source_url", "datahub_commit",
    "uncompressed_bytes", "compressed_bytes", "sha256", "message",
]


@dataclass(frozen=True)
class Matrix:
    path: str
    blob_sha: str
    blob_size: int
    commit: str

    @property
    def raw_url(self):
        return f"{RAW}/{self.commit}/{self.path}"

    @property
    def media_url(self):
        return f"{MEDIA}/{self.commit}/{self.path}"


def http_session():
    session = requests.Session()
    retries = Retry(
        total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def find_matrices(study_ids):
    with http_session() as session:
        response = session.get(f"{GITHUB_API}/git/ref/heads/master", timeout=TIMEOUT)
        response.raise_for_status()
        commit = response.json()["object"]["sha"]
        response = session.get(
            f"{GITHUB_API}/git/trees/{commit}", params={"recursive": "1"}, timeout=TIMEOUT,
        )
        response.raise_for_status()
        index = response.json()
    if index["truncated"]:
        raise RuntimeError("GitHub returned an incomplete DataHub file index")

    matrices = {}
    for item in index["tree"]:
        path = PurePosixPath(item["path"])
        study_id = path.parent.name
        if (
            item["type"] != "blob" or study_id not in study_ids or path.name not in FORMATS
            or path.parent.parent.as_posix() not in {"public", "crdc/gdc"}
        ):
            continue
        previous = matrices.get(study_id)
        if previous is None or PRIORITY[path.name] < PRIORITY[PurePosixPath(previous.path).name]:
            matrices[study_id] = Matrix(str(path), item["sha"], item["size"], commit)
    return commit, matrices


def lfs_info(pointer):
    lines = pointer.decode("ascii").splitlines()
    digest = next(line.split("sha256:", 1)[1] for line in lines if line.startswith("oid sha256:"))
    size = next(int(line.split()[1]) for line in lines if line.startswith("size "))
    return digest, size


def verify_chunks(chunks, expected_size, expected_digest, algorithm, sink=None):
    digest = hashlib.new(algorithm)
    sha256 = digest if algorithm == "sha256" else hashlib.sha256()
    if algorithm == "sha1":
        digest.update(f"blob {expected_size}\0".encode())
    size = 0
    first = True
    for chunk in chunks:
        if not chunk:
            continue
        if first:
            first = False
            if chunk.startswith(LFS_HEADER) or b"\t" not in chunk.split(b"\n", 1)[0]:
                raise ValueError("Source did not return an expression TSV")
        size += len(chunk)
        digest.update(chunk)
        if sha256 is not digest:
            sha256.update(chunk)
        if sink is not None:
            sink.write(chunk)
    if size != expected_size or digest.hexdigest() != expected_digest:
        raise ValueError(f"Source integrity check failed, received {size:,} of {expected_size:,} bytes")
    return sha256.hexdigest()


def save_matrix(chunks, target, size, digest, algorithm):
    if target.is_file():
        try:
            with gzip.open(target, "rb") as existing:
                existing_chunks = iter(lambda: existing.read(CHUNK_SIZE), b"")
                return verify_chunks(existing_chunks, size, digest, algorithm)
        except (OSError, EOFError, ValueError):
            pass
    with NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".part", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with gzip.open(temporary, "wb", compresslevel=1) as sink:
            sha256 = verify_chunks(chunks, size, digest, algorithm, sink)
        os.replace(temporary, target)
        return sha256
    finally:
        temporary.unlink(missing_ok=True)


def media_chunks(session, url):
    with session.get(url, stream=True, timeout=TIMEOUT) as response:
        response.raise_for_status()
        yield from response.iter_content(CHUNK_SIZE)


def download_study(study_id, matrix, output):
    target = output / f"{study_id}.tsv.gz"
    row = {
        "study_id": study_id,
        "format": FORMATS[PurePosixPath(matrix.path).name],
        "source_url": matrix.raw_url,
        "datahub_commit": matrix.commit,
    }
    for attempt in range(3):
        try:
            with http_session() as session, session.get(
                matrix.raw_url, stream=True, timeout=TIMEOUT,
            ) as response:
                response.raise_for_status()
                chunks = response.iter_content(CHUNK_SIZE)
                first = next(chunks, b"")
                if first.startswith(LFS_HEADER):
                    pointer = first + b"".join(chunks)
                    digest, size = lfs_info(pointer)
                    row["source_url"] = matrix.media_url
                    sha256 = save_matrix(media_chunks(session, matrix.media_url), target, size, digest, "sha256")
                else:
                    size = matrix.blob_size
                    sha256 = save_matrix(chain((first,), chunks), target, size, matrix.blob_sha, "sha1")
            return {
                **row, "status": "downloaded", "file": target.name, "sha256": sha256,
                "uncompressed_bytes": size, "compressed_bytes": target.stat().st_size, "message": "",
            }
        except (requests.RequestException, OSError, ValueError, StopIteration) as error:
            row["message"] = str(error)
            if attempt < 2:
                print(f"{study_id}: {error}. Retrying.", flush=True)
                sleep(2 ** attempt)
    return {**row, "status": "failed"}


def write_manifest(output, rows):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=output, prefix=".manifest.", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows[study_id] for study_id in sorted(rows))
    os.replace(temporary, output / "manifest.tsv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies-dir", type=Path, default=Path(CBIO_MUTATION_STUDIES))
    parser.add_argument("--output-dir", type=Path, default=Path(DATA_P) / "expression")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    study_ids = {path.stem for path in args.studies_dir.glob("*.csv") if path.is_file()}
    if not study_ids:
        parser.error(f"No study CSV files found in {args.studies_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    commit, matrices = find_matrices(study_ids)
    rows = {
        study_id: {
            "study_id": study_id, "status": "unavailable", "datahub_commit": commit,
            "message": "No continuous gene-level mRNA matrix in DataHub",
        }
        for study_id in study_ids - matrices.keys()
    }
    print(f"Found expression matrices for {len(matrices)} of {len(study_ids)} studies.", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {
            pool.submit(download_study, study_id, matrix, args.output_dir): study_id
            for study_id, matrix in sorted(matrices.items())
        }
        for result in as_completed(tasks):
            study_id = tasks[result]
            row = result.result()
            rows[study_id] = row
            print(f"[{len(rows)}/{len(study_ids)}] {study_id}: {row['status']}", flush=True)
    write_manifest(args.output_dir, rows)
    print(dict(Counter(row["status"] for row in rows.values())), flush=True)
    return int(any(row["status"] == "failed" for row in rows.values()))


if __name__ == "__main__":
    raise SystemExit(main())
