"""Freeze unused human/mouse families and paired tissue measurements."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import math
from pathlib import Path
import random
import zipfile

from compara import SOURCES, fetch, relations, proteins, keys, distinct_loci, locus
from intervention import verified
from zsv import save

TISSUES = ("adrenal gland","heart muscle","kidney","liver","lung","skeletal muscle","spleen","stomach")
SOURCE = SOURCES | {"danio_rerio":("Danio_rerio.GRCz11",41389,11525,2913)}
INPUTS = {
    "rna_tissue_hpa.tsv.zip":"735d0f5de5374946914e74949a760457f93b9ea4ca6200e0be55f22bb0473565",
    "rna_tissue_gtex.tsv.zip":"8b946d52357a762a79c0395b37ed30d7c56dbba3beba0c4451e1e9d3b52659f7",
    "mouse_development_TPM_M21_mm10.bb":"decf496f286d2bdfc71a11b6af0a2ae90fe3ce7ceedd7089503de0a710bd0375",
    "mouse_development_M21.categories":"464a5e436abc199730b5b7081ffe51f8d5a3d6f3313591cc1832217b0f50ab2a",
    "mouse_development_M21.facets":"c6689439d6a78c204776dbf0bd0a7997cffba373a871ef9772646a736dbe45b4",
    "HOM_MouseHumanSequence.rpt":"f824a9b19408052b1f02fc0869e858e51979f1c7b787ffa9085996ae78c424b3",
}
HISTORY = {"compara":"aaabd58ac66302a75bec8e405ff7ab6b6cc698e99f6658c2482e4154f9ce95e6",
           "fish":"b383a52f0fa0547c5d4f23cd63d7f0172ab9faa35eade0c68e5fb87f3dab0b33"}


def parse(x):
    v = float(x)
    if not math.isfinite(v) or v < 0:
        raise ValueError("Invalid TPM")
    return math.log2(1+v)


def human(path):
    values = defaultdict(dict)
    with zipfile.ZipFile(path) as z, z.open(path.stem) as inp:
        for r in csv.DictReader(io.TextIOWrapper(inp,encoding="utf-8-sig"),delimiter="\t"):
            tissue = r["Tissue"]
            if tissue in TISSUES:
                gene = r["Gene"]
                if tissue in values[gene]:
                    raise ValueError("Ambiguous measurement")
                values[gene][tissue] = parse(r["TPM"])
    return {g:[a[k] for k in TISSUES] for g,a in values.items() if len(a)==len(TISSUES)}


def mouse(root):
    import pyBigWig
    with (root/"mouse_development_M21.facets").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    names = [s.split("\t")[0] for s in (root/"mouse_development_M21.categories").read_text().splitlines()]
    if names != [r["label"] for r in rows] or len(names)!=len(set(names)):
        raise ValueError("Track order")
    index = defaultdict(list)
    for i,r in enumerate(rows):
        if r["Timepoint"]=="P0":
            key = r["Tissue"].lower()
            index[{"heart":"heart muscle","skeletal muscle tissue":"skeletal muscle"}.get(key,key)].append(i)
    if any(len(index[t])!=2 for t in TISSUES):
        raise ValueError("Expected two P0 records per tissue")
    values = {}
    duplicates = set()
    with pyBigWig.open(str(root/"mouse_development_TPM_M21_mm10.bb")) as b:
        for chrom,n in b.chroms().items():
            for _,_,text in b.entries(chrom,0,n) or ():
                _,_,_,gene,size,vector = text.split("\t")
                gene = gene.split(".")[0]
                v = vector.rstrip(",").split(",")
                if len(v)!=len(names) or len(v)!=int(size):
                    raise ValueError("Wrong number of bars")
                if gene in values:
                    duplicates.add(gene)
                values[gene] = [[parse(v[index[t][j]]) for t in TISSUES] for j in (0,1)]
    return {k:v for k,v in values.items() if k not in duplicates}, {t:[names[i] for i in index[t]] for t in TISSUES}


def additional(paths, records):
    from Bio.SeqIO.FastaIO import SimpleFastaParser
    by_tx = {r["transcript"]:r for r in records.values()}
    for sp in SOURCES:
        with gzip.open(paths[sp,"cds"],"rt") as inp:
            for title,s in SimpleFastaParser(inp):
                fields = title.split()
                r = by_tx.get(fields[0])
                if r is not None:
                    if not s.startswith(r["dna"]):
                        raise ValueError("CDS drift")
                    r["symbol"] = next((v.split(":",1)[1] for v in fields if v.startswith("gene_symbol:")),"")
                    r["offset"] = s[225:525] if sp=="mus_musculus" else r["dna"]


def run(history, inputs, out):
    from Bio.Seq import Seq
    for name,digest in INPUTS.items():
        if hashlib.sha256((inputs/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Incorrect source {name}")
    a,b = (human(inputs/f"rna_tissue_{tag}.tsv.zip") for tag in ("hpa","gtex"))
    assays,labels = mouse(inputs)
    assays.update({g:[a[g],b[g]] for g in a.keys() & b.keys()})
    paths,raw = fetch(history/"ensembl113",False,SOURCE)
    previous = []
    for name,digest in HISTORY.items():
        meta,rows = verified(history/name)
        if meta["scores_sha256"]!=digest:
            raise ValueError("Unexpected prior panel")
        previous.extend(rows)
    if raw != meta["sources"]:
        raise ValueError("Release changed")
    uf,edges = relations(paths,SOURCE)
    seen,peptides,used,spans = set(),set(),set(),{}
    for r in previous:
        seen.update(keys(r["dna"]))
        peptides.add(r["aa"])
        used.add(uf.find(r["gene"].split(".")[0]))
        if not distinct_loci([r],spans):
            raise ValueError("Historical conflict")
    with gzip.open(paths["homo_sapiens","cds"],"rt") as f:
        for line in f:
            if line.startswith(">") and line.split()[2].startswith("chromosome:GRCh38:22:"):
                g = next(v for v in line.split() if v.startswith("gene:"))[5:].split(".")[0]
                if g in uf.parent:
                    used.add(uf.find(g))
    candidates = sorted(p for p,(k,_,_) in edges.items() if k=="ortholog" and p[0][0].startswith("ENSG")
                        and p[1][0].startswith("ENSMUSG") and uf.find(p[0][0]) not in used)
    records = proteins(paths,{pid for pair in candidates for _,pid in pair},SOURCE)
    additional(paths,records)
    rng = random.Random(1445)
    rng.shuffle(candidates)
    counts = Counter()
    pairs = []
    for pair in candidates:
        family = uf.find(pair[0][0])
        if family in used or any(k not in records for k in pair):
            counts["used_or_unverified"] += 1
            continue
        if any(g not in assays for g,_ in pair):
            counts["missing_assay"] += 1
            continue
        rec = [records[k] for k in pair]
        if min(r["length"] for r in rec)<175:
            counts["short"] += 1
            continue
        seq = {r[k] for k in ("dna","offset") for r in rec}
        aa = {str(Seq(s).translate()) for s in seq}
        words = set().union(*(keys(s) for s in seq))
        if len(aa)!=3 or seen & words or peptides & aa or not distinct_loci(rec,spans):
            counts["overlap"] += 1
            continue
        used.add(family)
        seen.update(words)
        peptides.update(aa)
        pairs.append((family,pair,rec))
    n = len(pairs)//25*5
    if n<25:
        raise ValueError(f"Insufficient capacity {len(pairs)} {counts}")
    rows = []
    for i,(family,pair,rec) in enumerate(pairs[:5*n]):
        for (g,_),r in zip(pair,rec):
            y,z = assays[g]
            rows.append(dict(panel=i//n,external=int(i%n<n//5),family=family,identity=edges[pair][2],
                             **r,**{f"{arm}{k}":v for arm,q in (("y",y),("z",z)) for k,v in enumerate(q)}))
    print(len(candidates),dict(counts),len(pairs),n,flush=True)
    out.mkdir(parents=True,exist_ok=False)
    save(out,rows,inputs=INPUTS,previous=HISTORY,seed=1445,pairs=n,eligible=len(pairs),
         rejected=dict(counts),candidates=len(candidates),tissues=TISSUES,mouse_order=labels)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("history","inputs","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
