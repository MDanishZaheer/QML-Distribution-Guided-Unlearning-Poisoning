"""Cache already verified numeric analysis, avoiding another Drive prediction scan."""

from pathlib import Path
import hashlib

import pandas as pd

from src import artifacts


def analysis_tables(index_file, destination, build):
    index_file, destination = Path(index_file), Path(destination)
    code = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        code.update(path.name.encode())
        code.update(path.read_bytes())
    identity = {"index_sha256": artifacts._file_digest(index_file), "analysis_source": code.hexdigest()}
    marker = destination / "tables.json"
    if marker.exists():
        saved = artifacts.load_json(marker)
        if saved["identity"] == identity:
            tables = {}
            for name, checksum in saved["files"].items():
                path = destination / name
                if artifacts._file_digest(path) != checksum:
                    raise ValueError(f"Saved analysis table changed: {name}")
                tables[path.stem] = pd.read_csv(path)
            print("Loaded verified analysis CSVs:", destination, flush=True)
            return tables
    print("Building numeric analysis once from verified saved predictions:", index_file, flush=True)
    tables = build()
    destination.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, table in tables.items():
        if len(table.columns):
            path = destination / f"{name}.csv"
            table.to_csv(path, index=False)
            files[path.name] = artifacts._file_digest(path)
    artifacts.save_json(marker, {"identity": identity, "files": files})
    return tables
