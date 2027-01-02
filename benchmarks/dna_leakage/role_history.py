"""Separate retrospective panel design from same-run exposure in S114."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from forecast_pairing import ARMS, LEDGER
from frozen_tissue import COHORT
from intervention import verified
from quantitative_grid import GROUPS, locked, plan
from refit_ledger import SLOTS, require
from tissue_panels import blocks, catalog, contacts
from zsv import save

COMPOSITION = "c79a395a7dfd50151e644ac760f2f63e1640fbee4423aefe6da6d1a7e070f553"


def flags(flat, uf, sources, library):
    by_row = {}
    by_pair, by_component = defaultdict(set), defaultdict(set)
    for r, reasons in contacts(flat, sources, library):
        pair = r["mgi"]
        key = pair, r["species"]
        require(key not in by_row, "Repeated species within MGI pair")
        by_row[key] = reasons
        by_pair[pair].update(reasons)
        by_component[uf.find(pair)].update(reasons)
    return by_row, by_pair, by_component


def provenance(r, uf, result, reasons):
    pair, sp = r["mgi"], r["species"]
    group = uf.find(pair)
    require(group == r["block"], "Changed original component")
    direct, paired, inherited = result
    all_hits = inherited[group]
    require(bool(all_hits) == bool(int(r["past"])), "Unexplained history")
    return dict(past=int(r["past"]), direct=int(bool(direct[pair, sp])),
                pair_hit=int(bool(paired[pair])),
                **{k:int(k in all_hits) for k in reasons})


def exposure(cohort, ledger, selected):
    rows, data, groups, _, _ = cohort
    lookup = {(int(r["slot"]),r["source"],r["method"]):r for r in ledger}
    totals = defaultdict(Counter)
    for slot in SLOTS:
        for tag, q in plan(cohort, slot):
            sp, method = tag["source"], tag["method"]
            if method not in ARMS:
                continue
            record = lookup[slot, sp, method]
            require(all(str(v)==record[k] for k,v in tag.items()), "Changed assignment")
            training = set(groups[q["train"]])
            for role in ("val","test","zsv"):
                freq = Counter(q[role])
                n = 0
                for i in data[sp+"_"+role]:
                    s = selected[i]
                    require((s["source"],s["role"])==(sp,role) and int(s["slot_"+str(slot)])==freq[i],
                            "Changed query multiplicity")
                    hit = int(groups[i] in training)
                    stats = totals[i, method]
                    stats["appearances"] += freq[i]
                    stats["kin"] += hit*freq[i]
                    stats["exposed_draws"] += hit*int(freq[i]>0)
                    n += hit*freq[i]
                require(n==int(record[role+"_kin"]), "Unmatched exposure count")
                require(not n or (method!="family" and role!="zsv"), "Unexpected exposure")
    return totals


def run(root, mapping, reference, ledger, composition, out):
    if out.exists():
        raise FileExistsError(out)
    info, selected = verified(composition)
    m, records = verified(ledger)
    require(info["scores_sha256"]==COMPOSITION and m["scores_sha256"]==LEDGER
            and m["graph"]==info["graph"]==GROUPS, "Unknown archived inputs")
    cohort = locked(root, mapping, reference)
    require(info["reference"]==cohort[-1]==m["assignment_source"], "Unlinked assignments")
    selected = {int(r["index"]):r for r in selected}
    require(len(selected)==2264, "Missing original queries")
    totals = exposure(cohort, records, selected)
    folder = root.parent/"20261228_v06"
    old, panel = verified(folder/"panels")
    require(old["scores_sha256"]==COHORT and len(panel)==8500, "Unknown historical panel")
    accepted, sources, prior, library = catalog(folder)
    require(prior==old["prior"] and len(accepted)==old["eligible"], "Changed prior studies")
    flat = [r for pair in accepted.values() for r in pair]
    uf = blocks(flat)
    result = flags(flat, uf, sources, library)
    reasons = sorted(set(prior)-{"k562"})+["k562_interval","k562_word"]
    history = [provenance(r,uf,result,reasons) for r in panel]
    require(len(result[2])==old["components"] and sum(not h for h in result[2].values())==old["unused"],
            "Unexpected original component totals")
    output = []
    for i, s in sorted(selected.items()):
        h = history[i] if i<len(panel) else {k:"NA" for k in history[0]}
        require(str(h["past"])==s["historical"], "Mismatched query history")
        a,b = [totals[i,arm] for arm in ARMS]
        require(a["appearances"]==b["appearances"]==sum(int(s["slot_"+str(j)]) for j in SLOTS),
                "Unpaired queries")
        output.append(dict(index=i,source=s["source"],role=s["role"],**h,appearances=a["appearances"],
                           hf_kin=a["kin"],hf_exposed_draws=a["exposed_draws"],family_kin=b["kin"]))
    out.mkdir()
    save(out,output,ledger=LEDGER,composition=COMPOSITION,cohort=COHORT,prior=prior,
         graph=GROUPS,slots=list(SLOTS),reasons=reasons,
         note="Direct and paired hits use the old graph. Exposure uses the actual expanded training groups. External historical fields are undefined.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","ledger","composition","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
