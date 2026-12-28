"""Rebuild archived derivatives from unchanged originals after coordinate correction."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

from audit import read_panel
from windows import LEVELS

SOURCE = "e69778a756a8a3f9a362e0c17256c55ae0d1208eccc7b65782a8372b54c371f3"


def corrected(text):
    old = "site_idx = np.flatnonzero(sites)"
    if text.count(old) != 1:
        raise ValueError("Unexpected coordinate expression")
    return text.replace(old, "site_idx = np.flatnonzero(label)")


def load(path):
    spec = importlib.util.spec_from_file_location("archive_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.root/"build_panel.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Expected the archived generator version")
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"raw").symlink_to((args.root/"raw").resolve(),target_is_directory=True)
    patched = args.out/"build_panel.py"
    patched.write_text(corrected(source.read_text()))
    old, new = load(source), load(patched)
    comparisons = {}
    for org in ("human_chr22", "ecoli"):
        rng = np.random.default_rng(old.SEED)
        windows = []
        for level in LEVELS:
            path = args.root/"panels"/f"{org}_damage_{level}.jsonl"
            records, pairs = read_panel(path)
            changed = total = 0
            for i,j in pairs:
                parent, child = records[i],records[j]
                if parent["role"] != "original":
                    raise ValueError("Expected original first")
                s, mask = parent["sequence"], np.array(parent["sites"],dtype=np.int8)
                if level == LEVELS[0]:
                    windows.append(dict(id=parent["pair_id"],seq=s,sites=mask))
                # Paired counterfactual at exactly the stored pre-edit RNG state.
                paired = np.random.default_rng(0)
                paired.bit_generator.state = rng.bit_generator.state
                saved, labels = old.mutate(s, mask, float(level), rng)
                if saved != child["sequence"] or labels.tolist() != child["sites"]:
                    raise ValueError("Archive could not be replicated")
                modified, other = new.mutate(s, mask, float(level), paired)
                changed += int(not np.array_equal(other,labels))
                total += 1
            comparisons[f"{org}_{level}"] = dict(checked=total, changed_masks=changed)
        # Reuse the same per-pair pre-edit states as the archive to prevent RNG drift.
        rng = np.random.default_rng(old.SEED)
        new.OUT.mkdir(exist_ok=True)
        for level in LEVELS:
            path = new.OUT/f"{org}_damage_{level}.jsonl"
            with path.open("x") as f:
                for r in windows:
                    paired = np.random.default_rng(0)
                    paired.bit_generator.state = rng.bit_generator.state
                    old.mutate(r["seq"],r["sites"],float(level),rng)
                    s, y = new.mutate(r["seq"],r["sites"],float(level),paired)
                    for suffix,role,seq,lab in [("_orig","original",r["seq"],r["sites"]),
                                                ("_mut","mutant",s,y)]:
                        f.write(json.dumps(dict(id=r["id"]+suffix,pair_id=r["id"],role=role,
                                                sequence=seq,sites=lab.tolist()))+"\n")
    (args.out/"correction.json").write_text(json.dumps(comparisons,indent=2)+"\n")
    print(comparisons)


if __name__ == "__main__":
    main()
