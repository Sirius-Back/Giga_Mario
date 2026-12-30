"""Small executable registry. Run with --list or NAME followed by the script options."""
import argparse
from pathlib import Path
import subprocess
import sys
from typing import NamedTuple


class Experiment(NamedTuple):
    source: str
    tasks: tuple
    models: tuple
    splits: tuple


SITE = ("seq2site",)
ALL = ("seq2seq", "seq2site", "seq2expression", "seq2function")
RUNS = {
    "external_controls": Experiment("random", ALL, ("shared_rule","rule_memory"), ("absent","present","external_relative","external_copy")),
    "reciprocal_heads": Experiment("expanded_identity_graph", ("atac","ctcf"), ("gc_cpg","tissue_mlp","cad","cad_random","nt_pre","nt_random"), ("naive","family","hf_w7_t25","hf_w7_t60","family_gc")),
    "tissue_rebuild": Experiment("expanded_identity_graph", ("atac","ctcf"), ("tissue_mlp",), ("naive","family","hf_w7_t25","hf_w7_t60","family_gc")),
    "external_fit": Experiment("unseen_target_promoters", ("atac","ctcf"), ("tissue_mlp","nt_pre","nt_random","cad","cad_random"), ("naive","family","hf_w7_t25","family_gc")),
    "tissue_fit": Experiment("human_mouse_promoters", ("atac","ctcf"), ("tissue_mlp",), ("naive","family","hf_w7_t25","hf_w5_t20","hf_w7_t45","hf_w7_t60")),
    "k562_train": Experiment("K562", ("mpra","chip","atac"), ("legnet","bpnet"), ("random","hashfrag","union")),
    "new_domain": Experiment("unseen_domain", ("seq2expression",), ("support_ols","support_nn"), ("random","hashfrag","aligned","oracle")),
    "clade_chrom": Experiment("invertebrates", ("family_code","distal_gc3"), ("aa_nn","aa_ridge","gc3_ols","gc3_ridge"), ("assembly_unit","chromosome_out")),
    "spatial": Experiment("random", SITE, ("unet1d","dilated_cnn"), ("absent","present")),
    "pretrain_control": Experiment("random", SITE, ("global_cnn",), ("absent","present")),
    "calibrate": Experiment("random", ALL[:3], ("lookup","gc_ols","1nn","kernel"), ("absent","present")),
    "tandem": Experiment("synthetic_families", ("family_code",), ("k4_nn",), ("hashfrag","masked_hashfrag")),
    "mixed_graph": Experiment("synthetic_families", ("family_code",), ("k4_nn",), ("random","oracle","hashfrag","k4","vgae")),
    "balance": Experiment("unseen_promoters", ("tissue_rna","family_code"), ("nt_nn","nt_ridge","promoter_ridge","species_mean"), ("mgi","hashfrag")),
    "controls": Experiment("random", ALL[:3], ("lookup","gc_ols","1nn"), ("absent","present")),
    "train_probe": Experiment("random", SITE, ("mlp","local_cnn"), ("absent","present")),
    "copies": Experiment("intentional_copies", SITE, ("1nn","known_rule"), ("exposure_fraction",)),
    "global_heads": Experiment("random", SITE, ("global_cnn",), ("absent","present")),
    "matched": Experiment("random", SITE, ("mlp",), ("absent","present")),
    "leave_out": Experiment("random", SITE, ("1nn","kernel"), ("row","row_matched","family")),
    "matrix": Experiment("random", ALL, ("1nn","kernel","lookup","gc_ols"), ("random","hashfrag","pangenome","aligned","oracle")),
    "stress": Experiment("random", SITE, ("1nn",), ("random","hashfrag","pangenome","aligned","oracle")),
    "cyclic": Experiment("shifted", SITE, ("cyclic_1nn",), ("random","hashfrag","aligned","cyclic")),
    "challenge": Experiment("shifted", SITE, ("1nn","kernel"), ("random","hashfrag","aligned")),
    "windows": Experiment("augmented_windows", SITE, ("1nn","mlp"), ("random","component")),
    "rescore": Experiment("augmented_windows", SITE, ("archive_rule","local_cnn"), ("component",)),
    "clade": Experiment("invertebrates", ("family_code","distal_gc3"), ("aa_nn","aa_ridge","gc3_ols","gc3_ridge"), ("random","hashfrag","translation","combined","union5","union45","oracle","assembly_unit")),
    "coding": Experiment("orthology_proteins", ("family_code","distal_gc3"), ("aa_nn","aa_ridge","gc3_ols","gc3_ridge"), ("random","hashfrag","translation","combined","union5","union45","oracle","chromosome_out")),
    "rna_graph": Experiment("unseen_orthologues", ("tissue_rna","family_code"), ("aa_nn","aa_ridge","rna_ridge","species_mean"), ("mgi","k4","vgae")),
    "tss": Experiment("unseen_promoters", ("tissue_rna","family_code"), ("nt_nn","nt_ridge","promoter_ridge","species_mean"), ("random","hashfrag","k4","mgi","vgae","oracle","chromosome_out")),
    "expression": Experiment("unseen_orthologues", ("tissue_rna","family_code"), ("aa_nn","aa_ridge","rna_ridge","species_mean"), ("random","hashfrag","translation","combined","oracle","chromosome_out")),
    "local_sites": Experiment("augmented_windows", SITE, ("local_cnn","archive_rule"), ("random","component")),
    "rare": Experiment("augmented_windows", SITE, ("mlp",), ("random","component")),
    "upstream": Experiment("archived_pairs", SITE, ("1nn",), ("hashfrag_two_stage",)),
    "replay_site": Experiment("archived_pairs", SITE, ("1nn","mlp"), ("saved","fixed_test")),
}
MODELS = {
    "shared_rule": "Fitted local probability table or composition regression",
    "rule_memory": "Fitted rule with gated nearest-neighbour residuals",
    "gc_cpg": "GC and CpG proportions with the matched supervised readout",
    "nt_pre": "Frozen NT-v2-50m with supervised head",
    "nt_random": "Untrained NT-v2-50m with supervised head",
    "cad": "Frozen Caduceus-PH with supervised head",
    "cad_random": "Untrained Caduceus-PH with supervised head",
    "tissue_mlp": "Single or joint four-tissue peak detection per assay",
    "legnet": "Public MPRA-LegNet for K562 reporter activity",
    "bpnet": "BPNet-lite for CTCF and ATAC enrichment",
    "support_ols": "OLS with a target-domain ridge update",
    "support_nn": "Domain calibration with nearest-source residuals",
    "unet1d": "Two-level U-Net with concatenated skip connections",
    "dilated_cnn": "Five residual layers with exponentially spaced dilations",
    "k4_nn": "Forward 4-mer cosine nearest neighbour",
    "lookup": "Shared substitution counts at fixed coordinates",
    "gc_ols": "Intercept and GC count",
    "1nn": "Exact Hamming nearest neighbor",
    "global_cnn": "Two convolutions and a global dense readout",
    "mlp": "One-hot feedforward network, architecture fixed per experiment",
    "local_cnn": "Three width-seven convolutions",
    "cyclic_1nn": "Maximum direct matches over circular shifts",
    "archive_rule": "Audit original chr22 labels from the archived definition",
    "aa_nn": "Tripeptide cosine nearest neighbor",
    "aa_ridge": "Tripeptide kernel ridge",
    "nt_nn": "Trinucleotide nearest neighbour",
    "nt_ridge": "Trinucleotide kernel ridge",
    "promoter_ridge": "Trinucleotides and regional GC and CpG",
    "rna_ridge": "Tissue expression from peptide and nucleotide composition with tripeptide similarity",
    "species_mean": "Training tissue means within species",
    "gc3_ols": "Distal GC3 on visible GC3",
    "gc3_ridge": "GC3 regression with a tripeptide ridge residual",
    "known_rule": "Supplied adenine rule, diagnostic only",
    "kernel": "Kernel ridge on direct positional matches",
}
PLANNED = {
    "models": ["caduceus_finetuned","nucleotide_transformer_finetuned"],
    "sources": ["short_genomes"],
    "splits": ["paralog_graph"],
}


# Evidence targets are not executable registrations.
REFERENCE_PANEL = {
    "seq2site": ("spliceai", "pangolin", "segmentnt", "ntv3"),
    "seq2seq": ("segmentnt", "ntv3", "unet1d", "bpnet"),
    "seq2expression": ("borzoi", "alphagenome1", "alphagenome2_fold1", "cis_elastic_net"),
    "seq2function": ("crested", "ntv3", "alphagenome2_fold1"),
    "mpra": ("legnet", "ag1_mpra"),
    "chip": ("bpnet", "alphagenome2_fold1", "ntv3"),
    "atac": ("chrombpnet", "crested", "alphagenome2_fold1", "ntv3"),
}
PLANNED["models"].extend(sorted({name for names in REFERENCE_PANEL.values()
                                 for name in names} - set(MODELS) - set(PLANNED["models"])))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("name", choices=RUNS, nargs="?")
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.references:
        for task,names in REFERENCE_PANEL.items():
            for n in names:
                print(task,n,"implemented in some runs" if n in MODELS else "reference only",sep="\t")
        return
    if args.list:
        for name, run in RUNS.items():
            print(name,run.source,*(",".join(col) for col in run[1:]),sep="\t")
        return
    if not args.name:
        parser.error("Choose --list or an experiment")
    script = Path(__file__).with_name(args.name+".py")
    subprocess.run([sys.executable,str(script),*args.options],check=True)


if __name__ == "__main__":
    main()
