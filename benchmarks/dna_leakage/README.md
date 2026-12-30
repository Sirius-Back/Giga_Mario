# DNA leakage benchmark

GigaMario Bench measures whether related training sequences improve evaluation scores. GigaMario supplies split strategies in `src/splits`. The objective is to reduce optimism on new families while preserving transferable signal, coverage and balance. All current experiments are exploratory.

## Reproduce

Run from the root of this checkout. CPU training used Python 3.13.2, NumPy 2.3.5 and PyTorch 2.9.1. The audit requires only Python 3.10+. The standalone controls were also checked under NumPy 2.4.6 and 2.5.3. Use a fresh destination every time. Skipped probe tests indicate missing PyTorch.

```sh
B=benchmarks/dna_leakage
python -m unittest discover -s "$B" -v
python "$B/controls.py" --out runs/controls
python "$B/train_probe.py" --out runs/neural
```

The two replay commands require historical inputs, held separately. Set PAIRED to out_splits50k and REALISTIC to realistic_panel. Omit --realistic for a paired-only audit.

```sh
python "$B/audit.py" --paired "$PAIRED" --realistic "$REALISTIC" --out runs/audit
python "$B/replay_site.py" --paired "$PAIRED" --out runs/replay
```

| Input | Contract |
|---|---|
| records.jsonl or panels/{organism}_damage_{level}.jsonl | Unique id, pair_id, role (original/mutant), sequence. Exactly two records per family in this adapter. |
| fold.csv | Pipe-delimited ID and fold. zsv is the locked external set. |
| splits_hashfrag_ratios/{method}/split.csv | ID, train_test and fold, pipe-delimited. Labels train, val, test, zsv. |
| splits/hashfrag/hashfrag_work/hashFrag.homologous_groups.tsv | Two columns without header. Forward hf_ tokens must reproduce the archived fold map. |
| runs/summary.json and runs/{panel}/ | Realistic split status, counts, fold.csv and splits/{method}/split.csv. Keep explicitly failed combinations. |

Original records SHA-256 `0bd0fcaaa0c337ce625ddfcf6296133049259de98a875df693b1640537f7e8ab`. Preserve row order for historical labels and ties. Run the audit first. Verify manifests, counts and projections before training. Neural outputs include predictions, weights, epoch traces and environment metadata. The replay indexes rows from zero. Keep protected materials and large outputs outside Git.

## Current experiments

- **controls.py** draws ten panels, seeds 101–110. A panel has 256 queries, 512 training records, 64 bases and 10% substitution probability, allowing zero changes. A reversed-input learned lookup tests complement mapping, a local lookup predicts A and nearest neighbor copies a label. GC-only least squares estimates standardized GC count, a normal family effect or their normalized sum. These are calibration tasks.
- **train_probe.py** draws five panels, seeds 201–205, conditioned on nonzero mutation. It fits 60 CPU models. Each panel has 512 training parents, 128 validation and 128 test mutants, and 256 independent external mutants. Replace 256 unrelated parents with relatives of the same validation and test queries. Keep background, initialization and batch order paired. The MLP has two 512-unit hidden layers. The CNN has three width-seven layers with 48 channels. Each model emits a random family mask and the A indicator. Compare individual loss against the sum of both losses. Adam at 0.001, batches of 32, gradient norm cap 5, epoch 30 for every run. Only active heads are scored.
- **audit.py** compares known partner exposure in saved partitions, fixed-test replay and common allocation. The legacy adapter at 78129af uses hashFrag groups for test, then samples validation IDs from the remaining pool. Fixed-test replay keeps test and zsv membership and samples whole groups for validation. Common allocation shuffles groups, then fills cumulative test, validation, train quotas (4008, 3599, 32393) with possible overshoot. Seeds 42–51 vary allocation on one panel. Random uses singleton groups. GC and k-mer are audited in their saved configurations only. The original-window overlap audit is same-strand only and counts rows including repeated transcripts.
- **replay_site.py** uses the original mask stream, seed 42, two 1024-unit hidden layers, batches of 64, Adam at 0.001, clipping at 5 and epoch 20. Both arms deliberately retain the historical RNG coupling to isolate allocation. Test membership is fixed, its exposure can change. One-hot dot products give exact Hamming nearest neighbors, ties resolved by first training row.

## Design for confirmation

| Stage | Panel and target | Comparison |
|---|---|---|
| S0 | Deterministic RC, A indicator, GC regression, independent label shuffle and shared family labels | Oracle, chance/permutation, lookup, OLS, nearest neighbor and capacity controls |
| S1 | Families of 2/5/20, lengths 100/256/1024, divergence 0/0.02/0.10/0.20/0.40, partial matching, indels, reverse strand | One-factor sweeps first. Vary transferable and family signal independently. Add seq2seq family-specific recoding, position masks and numeric family effects. |
| S2 | Genomic backgrounds with known planted labels, then annotated windows with simulated descendants | Rebuild by locus before augmentation. Track isoforms, versions, strand, overlapping windows, repeats, prevalence and annotation source. |
| S3 | Multi-chromosome measured binding/accessibility profiles and MPRA activities | Hold out components, chromosomes and independent assays in separate tracks. Fit BPNet on profiles, 1D U-Net on masks, LegNet on activity. Include dilated CNN and small transformer. |
| S4 | Independent cohorts or species, harmonized label definition | Lock all choices. Measure external transfer once. Distinguish species shift and homolog exposure. |

Plan for at least 10 independent panels and 3 paired initialization seeds per retained cell, revised by precision analysis on development data. Separate streams for ancestry, targets, allocation, training and resampling. Freeze an independent confirmation set. Pilot test traces are ineligible for confirmation.

**Candidates.** Compare random, chromosome-out, oracle families, GC/k-mer, MMseqs2, upstream [hashFrag](https://github.com/de-Boer-Lab/hashFrag) run hierarchically for test and validation, [SpanSeq](https://doi.org/10.1093/nargab/lqae106) or [DataSAIL](https://doi.org/10.1038/s41467-025-58606-8). Benchmark pangenome with a preselected k grid, and GCN/VGAE only where their required homology inputs exist. Use the same development search budget. For a new candidate, collapse hard equivalences (replicates, linked windows and RC), weight softer edges by local alignment coverage or shared graph paths and minimize crossing weight subject to sample and stratum limits. Ablate each edge source, then balance penalties. Synthetic ancestry, locked labels and post-fit scores are evaluator-only.

**Gates.** Select the external cohort by complete components before augmentation. For chromosome-out, use a reference assembly and chromosome allowlist, expand intervals to actual receptive fields, purge crossing links and record losses. For random, declare expected overlaps. Reject duplicate IDs, missing predictions, undeclared crossing, external contamination, empty outcomes, missing classes or exceeded size/retention limits. Proposed feasibility targets are ±1 percentage point per split, at least 95% retention and sufficient positive and negative families for the precision target. Keep infeasible cells and reasons. Archive original counts even if a matched-size follow-up is possible.

**Models.** Predeclare training, permutation and positive-control criteria. Flag train macro-F1 below 0.90 on balanced mask pilots as weak fit. This exploratory screen requires calibration before confirmation. Evaluate a transferable rule on unseen families. A ceiling limits sensitivity. Report poor fit, failures, low power and distribution shift separately. Require a paired architecture-by-exposure interaction at comparable fit and check parameter and budget sensitivity. Compare single versus joint losses, auxiliary weights, label availability across heads, and matched random initialization versus pretrained encoders. Evaluate [Caduceus](https://proceedings.mlr.press/v235/schiff24a.html) and [Nucleotide Transformer](https://doi.org/10.1038/s41592-024-02523-z) in a second phase. Separate pretraining overlap. Check [AlphaGenome 2 access](https://deepmind.google/blog/alphagenome-2-deciphering-how-cells-read-dna-to-better-understand-disease/) before planning a fine-tune.

**Diagnostic intervention.** For a higher-is-better score define D = score(present) − score(absent). For losses reverse the subtraction. For each realized split replace train relatives of exposed evaluation families by matched unrelated records. Hold query IDs fixed, match training size and covariates, and recompute scores on the entire evaluation set. Also evaluate all methods on a common independent cohort. The all-present versus all-absent control establishes sensitivity only. Compare full native workflows separately from common allocation on frozen inferred groups.

Require a positive lower bound for the paired reduction in validation optimism against hierarchical hashFrag, and external utility above a preregistered noninferiority margin. Require acceptable coverage and balance. Report trade-offs. At a floor test equivalence with a prespecified margin and report any utility gain separately.

Use per-position macro-F1 and exact sequence accuracy for RC, positive-class AUPRC and macro-F1 for masks, profile likelihood and count correlation for profiles, Spearman and error for activity. Resample independent panels then families, recomputing nonlinear scores on all retained records. Keep paired arms together and average optimization seeds within panels. Use paired 95% intervals, Holm correction for confirmatory contrasts and explicit equivalence intervals for evidence of negligible effect. Set biological tolerances before opening confirmation results.

## Read back a completed pilot

Run `python "$B/verify_pilot.py" runs/replay "$PAIRED" runs/neural` in the training environment with the default seed sets and the historical models_hashfrag_ratios/summary.json available. This independently recomputes binary macro-F1, reloads every tensor checkpoint, checks all stored class predictions and held query identities, compares archived nearest-neighbor scores and spot-checks first-tie selection by exhaustive Hamming search. Do not run with assertions disabled.

## Primary outcomes (supersede the exploratory intervention criterion)

Report ZSV and G = validation − ZSV per task and head. For losses use ZSV − validation, so positive means optimistic. Keep the signed test gap and the fraction of relatives in each split as secondary outcomes. A smaller gap must preserve ZSV within a frozen margin. Negative gaps require shift assessment. The paired exposure intervention D is a diagnostic. When ZSV and G are both high, first inspect shared families, RC, loci and weak homology with all development partitions. Quarantine overlap. If isolation passes, compare paired exposure arms and independent transferable-rule controls. Report unresolved exposure separately. Never select by ZSV. Recompute the initial pilot with `python "$B/zsv.py" --root "$PILOT" --paired "$PAIRED" --out runs/primary` after verifying weights.

## Archived genomic windows

`python "$B/windows.py" --root "$REALISTIC" --out runs/windows` reconstructs each original from the supplied reference and requires an exact match. Group equal loci, overlapping 256-base intervals and shared 41-mers on either strand across all five versions. Pick the best size error over 64 deterministic block orders, with a one-percentage-point limit. Keep all rows for historical comparability. Random shuffles only non-ZSV labels at identical sizes. Refit the historical one-hidden-layer MLP for six fixed epochs and score exact Hamming 1-NN (resubstitution on train). Characterize class support and training fit before interpretation. Five damage levels share families. Sequence links use archived descendants for conservative quarantine and do not establish absence of more remote homology.

## Matched MLP

`python "$B/matched.py" --out runs/matched` runs seeds 301–310 on CPU, paired as in train_probe.py. The first epoch with train macro-F1 ≥0.995 on every active head is the matched endpoint. Retain epochs 30 and 60 for equal-budget comparisons. Do not select by evaluation scores. Include only complete pairs at each endpoint and report failures. Scores are computed on all roles each epoch for diagnosis. Reload selected weights before accepting predictions. This comparison matches fitted accuracy, not the optimization trajectory or pretraining.

## Rare sites

`python "$B/rare.py" --root "$REALISTIC" --windows runs/windows --out runs/rare` reloads the 20 MLPs and fits matched versions with positive weight equal to the negative/positive ratio in train. Check every hard prediction against the saved checkpoint. Requires scikit-learn. The decision threshold remains 0.5. AP is average precision with prevalence as reference. Validation rows carry the primary gap, test rows the secondary gap.

## Fixed-origin stress test

`OPENBLAS_NUM_THREADS=1 python "$B/stress.py" --out runs/stress` uses hashFrag 1.0.2 with BLAST+, and builds the native pangenome module. Each of five seeds has 1,000 pairs at each of three substitution probabilities. Parents and masks are shared across rates. Hold 200 pairs out before clustering. Shuffle row order. Compare official hashFrag search, processing and grouping modules (words 7,11 and thresholds 25,45,60), pangenome k=15,21, and exhaustive gapless direct/RC identity components (50%,60%,70%). Only oracle sees family labels. Assign groups identically with a one-point size tolerance. Score 1-NN on random inherited masks. Train resubstitution is trivial. Seeds 401–405 are exploratory. Fixed coordinates favor aligned identity and the prediction model uses the same geometry, so inspect known-family purity independently. Exact dense identity costs quadratic space. Do not extrapolate to unaligned inputs, select thresholds on ZSV or claim full upstream workflow results.

## Coordinate replay

Run `python "$B/coordinates.py" --root "$REALISTIC" --out runs/corrected` on Linux with the archived script of the exact recorded digest. This checks every archived derivative, then uses the updated post-indel label indices under the identical per-record RNG state. Files are created in a new directory. Rerun windows.py and rare.py with that directory as root. The read-only reference inputs are linked. The original task is an inherited simulated mask, not a rescan of experimentally measured sites.

## Independent stress follow-up

`OPENBLAS_NUM_THREADS=1 python "$B/challenge.py" --out runs/challenge` repeats the 40% substitution case with seeds 501–505, hashFrag words 5,7 and thresholds 15,20,25, a fixed 50% aligned identity threshold, and row-random allocation. A second arm circularly shifts one family member by ten positions, retaining a family-specific output code. Use 1-NN and kernel ridge with exp(−15 × mismatch fraction), penalty 0.01 and fixed zero decision boundary on ±1 targets. All predictors use direct, gapless inputs and can miss the shifted relationship. The ancestry audit is independent. Count failed quotas explicitly.

## Cross-validation controls

`OPENBLAS_NUM_THREADS=1 python "$B/leave_out.py" --out runs/loo` evaluates row LOO (255 training rows), matched row LOO (254 after removing one additional unrelated row), and family deletion (254). Each validation row and corresponding independent test and ZSV query use the same fitted predictor. Macro-F1 pools the 256 out-of-fold predictions per role. Ten seeds 601–610. Exact kernel deletion uses exp(−5 × mismatch fraction) and penalties 0.01 and 10. The mixed control is intentionally oracle-assisted on 80% of positions. The 50% copied ZSV control is deliberately invalid and must never enter a ranking. LOO is an evaluation policy, not a regularizer.

## Minimal dispatcher

Run `python "$B/registry.py" --list` for the supported source, task, model and split sets of each experiment. Use `python "$B/registry.py" controls --out runs/controls` to execute. Task-specific controls run only on compatible heads. `PLANNED` is a backlog, excluded from executable combinations. Source adapters build arrays, splitters assign IDs, models see training labels only, and zsv.py checks isolation and computes signed gaps. Existing archive adapters stay separate. Tests live under `tests/` in this directory.

Run `python cyclic.py --challenge RUN/challenge --out RUN/cyclic`. All 100 rotations enter the direct 1-NN score. Grouping also checks the opposite strand, with at least 50 matching bases. The rows have an inherited random vector independent of the chosen origin. This quadratic control is specific to the circular simulation.

Run `python matrix.py --stress RUN/stress --out RUN/matrix`. Reuses 75 folds from seeds 401–405. Score 1-NN and ridge on reverse complementation, adenine positions, family masks, normalized GC, GC plus a Gaussian family offset (divided by sqrt(2)), and a synthetic binary class given by the sign of that mixture. Count tables or least squares provide learnability checks. Report MSE and ZSV minus validation MSE for continuous outputs, macro-F1 and validation minus ZSV for all others. A high training score from self-retrieval alone cannot establish transfer.

Replay the same archive with `--streams legacy`, `--streams labels` and `--streams separate` in different output directories. SeedSequence([1392,42]) supplies independent children 0 and 1 for masks and minibatch order. The middle arm changes only labels. All preserve DNA, assignments and model initialization. Inspect composition.json for G/T agreement. The default retains the historical seed.

Run `python "$B/verify_pilot.py" runs/labels "$PAIRED"` for each output directory. Optionally add the neural_v2 folder as a third argument to check the original small probes. Avoid Python -O, which suppresses assertions.

## CPU checks before review

The observed environment used Python 3.13.2, pytest 8.4.2 and PyTorch 2.9.1 on CPU. test-overlay.txt records the extra packages for this particular existing environment. It is not a standalone lockfile. With this environment and a fresh scratch directory RUN, execute from the checkout root.

```bash
B=benchmarks/dna_leakage
python -m pip install --no-deps -t "$RUN/overlay" -r "$B/test-overlay.txt"
export PYTHONPATH="$RUN/overlay:$PWD" CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m pytest -q "$B/tests"
python "$B/registry.py" controls --out "$RUN/controls"
python -m pytest -q tests
```

Integration tests read prokaryotes/{gtf,mpra,expr_file_mappings.csv} and output/pipeline_prok from the repository root. Check the original inputs and their matching saved splits before attempting a full reproduction. Generated placeholder files would invalidate these tests.

The hashFrag pipeline accepts `--hashfrag-validation group` or Hydra `hashfrag_validation=group`. This uses the same canonical block shuffle and seed as the paired replay, leaving test and ZSV unchanged. It rejects missing assignments, group crossings and validation overshoot beyond one percent of the train pool (minimum allowance one row). Legacy remains the default. Use fresh output directories to avoid reusing unrelated homology results.

Run `python "$B/upstream.py" --paired "$PAIRED" --out runs/upstream`. Replay the official allocation twice at 90/10, seed 42, on all archived group tokens then on the remaining pool. Report forward IDs only. Benchmark both historical and independent labels with exact 1-NN. Search and grouping are held fixed.

Run `python "$B/local_sites.py" --root runs/corrected --windows runs/corrected_windows --out runs/local_sites`. On corrected chr22 at 0.10, verify every original against the archived forward rule. Inspect disagreement in descendants separately. Fit three width-seven layers with 32 channels for 12 epochs, ordinary and weighted, seed 1419. Threshold 0.5 is primary. A validation-tuned operating point is diagnostic only.

For new panels quota.py rejects empty roles, deviations beyond 1 percentage point (one record minimum) and missing binary classes when supplied. SBS assigns whole blocks with global record quotas and per-stratum tie breaking. One- and two-block outputs are retained for upstream visualization only and rejected for benchmarking.

Run windows.py with --source-first on corrected inputs. Only source windows and the planned number of records enter grouping and allocation. Descendants can veto a run. The same ZSV IDs apply across all levels and policies. Without this option the historical retrospective audit remains available.

Run audit_mmseqs.py --root corrected --old realistic_panel --windows source_first --out audit_mmseqs. Keep all historical roles as diagnostics. For each of five corrected levels, remove the source-first ZSV, collapse exact/RC sequences, run identity/coverage (0.8,0), (0.8,0.8), (0.9,0.8), expand groups and require the 81/10/9 train/test/val quotas. No ranking by holdout score.

Run windows.py --source-first --quarantine with fresh output. Only if the audit finds a new cross-boundary link, remove all development rows in affected components across all levels. Preserve every frozen external ID. Reallocate intact development components at matched record quotas and record the exclusions in *_excluded.txt.

Use rescore.py --old realistic_panel --root corrected --windows frozen --out rescore. Audit every inherited label by nominal level and presence of short or long indels using replayed archived states. Gain and loss count positive positions relative to inheritance. Fit the fixed local CNN at 0.10 with fresh labels and unmodified internal and external assignments.

Version 2 of audit_mmseqs.py verifies the original ID order. Use this version for the historical stratum counts. Earlier runs used the order of the cluster file.

Run compara.py --root ensembl113 --download --out compara with Biopython and GNU sum. Release 113, GRCh38 and GRCm39. Only high-confidence one-to-one orthologues and within-species paralogues are eligible. Connect all human and mouse relations before sampling one pair per component. Sample paralogues first, then orthologues from unused components, so results describe these selected strata. Primary chromosomes, no ambiguous residues, protein length at least 150, first 100 codons visible. Retain the GC fraction at third positions of codons 101–150 for a separate continuous control. Freeze one fifth of families for ZSV. The release-specific IDs, translations and checksums stay with the data.

Run coding.py --source compara --out coding. Five disjoint panels per relation. The only visible input is the first 300 CDS bases with a known reading frame. Compare hashFrag 7/25, 7/45, 5/15, 5/20, local protein matches at E ≤ 1e-4, their union with 7/25, row random and oracle. All allocate intact blocks at 80/10/10 within one percentage point. Score synthetic family codes by 1-NN and ridge on tripeptide cosine similarity. Separately predict the next 50 codons' GC3 using visible GC3 and optionally a tripeptide ridge residual. Training labels are fit separately, with penalties 0.05 and 0.5 respectively. No ZSV tuning. Timings are cumulative within a word setting and incremental for the union.

Run archive.py --capture DATA_ROOT --snapshot PRIVATE --out AUDIT once. From a clean checkout run archive.py --snapshot PRIVATE --out NEW_AUDIT without the original working trees. These checks reproduce the published aggregate values and assignment audit. Original environments cannot be inferred. The private snapshot includes local unpublished sources and third-party data, excluded from Git.

Run intervention.py --source compara --coding coding --out intervention. Independently validate the ID and role contract and recompute all predictions and scores. For each allocation, remove training relatives of validation queries versus an equal count of same-species records from training-only families matched by visible GC3. Use three tie-breaking seeds where exposure exists. Delta is exposed G minus clean G, zero by construction in fully isolated arms. These conditional comparisons cannot identify other sources of confounding.

Run copies.py --out copies for 10 fixed panels and 0, 25, 50, 75 and 100 percent intentional exact val/test copies in train. Training size is fixed, queries are unchanged, ZSV remains isolated. The deterministic adenine rule is supplied to show saturation. It is not a learned result.

See [protocol 0.3](PROTOCOL.md) for the frozen development conditions, future independent panel requirements, tolerances and simultaneous decision rule.

For coding.py the chromosome arm assigns whole species/assembly/chromosome blocks among development rows. The same ZSV as all other arms is family-held and can share chromosome names with train. Filter overlapping closed coding spans before forming panels. The chromosome arm is a separate metadata control, excluded from sequence-only rankings.

Run identity.py --source compara --coding coding --out identity. Use the smaller of the two full-protein identities reported by Compara, not local identity. Upper edges are exclusive, except at 100%. For each feasible allocation count intact pairs in inferred groups and rows sharing a component with a different annotated family. Other-family links are not proven biological false positives.

Run compara.py --root ensembl113 --download --exclude compara --out fish. This requires the original cohort digest. Coding and intervention scripts accept this new source directory unchanged. The chromosome list includes GRCz11 chromosomes 1–25. The two additional unions (5/20 and 7/45 with protein edges) are reported only on this follow-up. For every cell compute a train-mean GC3 baseline on the same ZSV.

Run coding_qc.py --coding coding --out quality for each cohort. This rechecks external MSE from the prediction archive and records training class support, recall and train-mean baseline gain. Report all fits and flag a non-positive gain.

Run edge_audit.py --source compara --coding coding --out edge_audit. Compare the maximum score per unordered pair to the inclusive threshold, then verify every group against the original hashFrag output. Cross counts direct edges between different sampled families.

Run nested.py --source compara --match fish --out nested then coding.py --source nested --out nested_coding --extra-unions and the standard intervention, identity, coding_qc and edge_audit stages on nested. This draws within each original role, using only the number of families from the second cohort. The mammal panels overlap the original experiment. Use the same allocation seeds as the larger mammal runs.

Run reassign.py --source compara --coding coding --out reassign, analogously for fish and nested. All feasible groupings are fixed. The seed range 144100–144119 changes only group allocation after canonical relabelling. Average absolute gaps inside panels separately from signed gaps. Never treat these twenty fits as new families.

## Full pipeline I/O tests

From the repository root in an environment with the pipeline dependencies run

```sh
python benchmarks/dna_leakage/io_fixture.py /path/to/raw /new/local/temp/tree
(cd /new/local/temp/tree && python -m pytest -q -rs tests)
```

This uses git archive HEAD, requires Python 3.12+ and hard links, and refuses an existing output tree. Use a fast local temporary filesystem for the many short-lived files. The raw directory needs two files from the archived K-12 NC_000913.3 reference for GCF_000005845.2, ecoli.gff.gz (SHA256 afdf03dc1d06e423d874ee29d9e0df14f5d32baf893f4da9f93aa721eb5f495e) and ecoli.fna.gz (a96d3cfa58c88d477013c768f90a11d2386d42a70d566abfb6d9013dcbd24255). Run the original tests without editing any test or silently substituting missing input in production. CTLab used Python 3.13.2, pytest 8.4.2, torch 2.9.1, pyfaidx 0.9.5, transformers 4.48.3, torchmetrics 1.9.0, tensorboard 2.22.0, NumPy 2.3.5 and CPU execution.

The test contract fixes 37,791 rows, 30,611/3,779/3,401 training/test/validation records and a specific E. coli locus. Preserve authentic K-12 gene coordinates and IDs for the first block. Explicitly prefix additional blocks with IOrepeat. Unique synthetic fractional values exercise the join for every key. Real pipeline stages generate all matrices, windows, IDs and split files. IO_ONLY.json records input hashes and counts. This checks software I/O. It cannot reproduce historical measured MPRA, biological diversity or original row identities. Do not use any output for model evaluation.

The tiny-split integration test expects the destination to reference the source. When running on separate filesystems the shared split helper attempts symlinks after hard links. On hosts blocking both, the copy fallback preserves bytes. Use one filesystem for the file-identity test on those hosts.

The independent orthologue evaluation and its pre-fit capacity amendment are specified in [EXPRESSION.md](EXPRESSION.md). This is separate from the 0.3 confirmation criteria.

Run rna_panel.py --history PREVIOUS_ROOT --inputs INPUTS --out rna with pyBigWig 0.3.30 and Biopython. Obtain the two RNA tissue archives from https://v25.proteinatlas.org/download/tsv/, the M21 TPM track, categories and facets from https://hgdownload.soe.ucsc.edu/gbdb/mm10/mouseDevTimecourse/ and HOM_MouseHumanSequence.rpt from https://www.informatics.jax.org/downloads/reports/. File hashes in the script refer to the archived versions. The panel includes per-gene measurements and stays outside Git.

Run expression.py --source rna --inputs INPUTS --out expression. Use one deterministic closed-form fit per allocation. The fixed kernel averages tripeptide cosine, peptide composition cosine and nucleotide composition cosine equally. Training species means are subtracted before fitting and restored for prediction. MSE decomposes into gene-level and centered tissue-profile MSE. All assignments retain their predictions, groups and queries on disk. A primary score uses the first assay on each species. Replicate metrics rescore these same predictions without refitting. Replicate train metrics refer to held-out measurements on training genes.

Run rna_graph.py --source rna --inputs INPUTS --out rna_graph after expression.py. Match exact species and unambiguous symbols in the frozen mouse–human report. The K4 baseline and ClassicVGAE use mutual nearest neighbours in forward 4-mer count cosine and posterior mean cosine. The input graph contains the undirected union of four nearest neighbours. The objective equally weights average positive and negative logistic losses across unordered pairs plus mean KL per node and coordinate. Save all 20 epoch losses and final encoder checkpoints per training seed. The role head is unused. This tests this encoder and grouping rule, not every production GCN variant.

Run rna_audit.py --source rna --runs expression rna_graph --out rna_audit. Recompute assignments, predictions and scores. Delta is exposed gap minus gap after removing validation relatives. Control deletions are matched within species by minimum total absolute GC difference. Queries remain fixed. This measures a conditional effect on these two-member families.

Run gcn_audit.py --source rna --graph rna_graph --out gcn_audit. Replay all final means and group memberships. Compute partner midranks and grouping on development records after one or two steps of normalized aggregation, learned projection with self-loops only, first hidden layer, final posterior means and equal-weight fusion with input cosine. The isolated projection uses already learned weights and is not an independently trained MLP.

Run promoter_source.py --source rna --root GENOMES --out windows using UCSC hg38.2bit and mm39.2bit from goldenPath/ASSEMBLY/bigZips. Then use --source rna --windows windows --root CDNA --out promoters with release 113 cDNA archives. Check the first 25 transcript bases in the oriented 300-base TSS window (−200 through +99). Reject short first exons when these bases disagree and exclude across-family shared 41-mers and overlapping promoters. Preserve the roles of retained families. This post hoc design is exploratory.

Run tss.py --source promoters --inputs INPUTS --out tss then rna_audit.py --source promoters --runs tss --out tss_audit. No translation or CDS features. Keep the 0.4 paired-assay design and five panels. The kernel equally weights trinucleotide cosine and exp(−squared distance/8) on GC and CpG fractions divided by 0.15 and 0.04 respectively, over the complete window and three contiguous 100-base segments. This is post hoc. Require retained families and both positive skills before interpreting any contrast. The MGI arm has external annotations. Compare GCN with raw 4-mer graph separately.

Run global_heads.py --out global_heads. Five new fixed panels with seeds 14570–14574. Two local convolutions feed a global dense readout. Use Adam 0.001, batches of 32 and 60 epochs. Compare first train macro-F1 ≥0.995 on every active task and final budget. The auxiliary target is an adenine rule with loss weight 0.25, 1 or 4, or independent row noise at weight 1. Independent encoders have separate parameters and identical starting values.

Use `python quota_check.py --run RUN --out OUT` on expression or TSS groups. A feasible count does not guarantee both species in training. Pair only panels with complete repeats on both sides.

Run `python balance.py --source PROMOTERS --run TSS --out OUT` after exact quota checks. For MGI, 7/25 and 5/20 compare first feasible assignment vs minimum squared standardized mean deviations of species, GC and CpG fractions and squared fractions over 32 proposals. Keep groups intact and exclude impossible panels in pairs. This exploratory sensitivity is distinct from the original allocator.

Run `python mixed_graph.py --out OUT` on synthetic controls. Ten independent panels per case, 200 families each, 40 external. First five development, last five held. Five assignments. Compare oracle, random, hashFrag 7/25 and 5/20, forward 4-mer mutual neighbours and the same VGAE adapter at seed 1447. Record pair errors and family-code retrieval using 4-mer 1-NN. These artificial signals test exposure only.

Use `python profile_audit.py --source PROMOTERS --run TSS --out OUT` to replay the species-level train and external decomposition. Check agreement against pooled errors before reporting gains.

Run `python tandem.py --out OUT` after mixed_graph. Predeclare seeds 14620–14639 of the complex generator. Compare 7/25, 7/45 and 5/20 with and without masking exact tandem runs of at least four copies and 24 bases for periods 1–12. Five assignments. Count false pairs, lost pairs, feasibility, Z and both gap summaries. No inference about real RNA from the random code endpoint.

Fetch NEW from expanded.py with compara.fetch into INPUTS/outgroups then run `python expanded.py --history PREVIOUS --inputs INPUTS --out OUT`. Five-species connected components exclude the three prior registries. Keep at most one pair per component and at most 250 pairs per panel. Use five panels separately per relation with the largest multiple of five pairs that fits and a minimum of 25. This feasibility study does not meet the locked confirmation target. Count older external component crossings per original panel before evaluating anything.

Run `python clade.py --source EXPANDED --out OUT` only for an accepted expanded cohort. Use the same hashFrag, translated similarity, unions, random, chromosome and family methods as the coding challenge. Report all 20 technical repeats and matched contrasts by panel. Keep paired code and downstream composition distinct from measured assays.

Run `python calibrate.py --out OUT` on seeds 14650–14669. Compare 512 equally sized training records with parents present or absent on the same 128 validation, 128 test and 256 external queries. Use 1-NN, positional exponential kernel ridge, lookup or GC regression across nine outcomes. The family code is independent between families. Independent noise is per row. Assess 95% paired panel intervals against ±0.01 on gap changes in macro-F1 or MSE for unit-variance targets. Retain all training failures and saturations.

Run `python noise_audit.py --source CALIBRATE --out OUT`. Verify that the paired change in MSE gap equals the changes in prediction variance, squared mean error and negative twice the target covariance. The fixed target variance cancels.

Run `python pretrain_control.py --baseline GLOBAL_HEADS --out OUT` on seeds 14570–14574. Fit only the adenine objective for 20 epochs on 1,024 random sequences disjoint in 16-mers from the full downstream panel. Transfer the encoder only, resetting both heads. Compare scratch, frozen and fine-tuned encoders on mask and shared1 with the same downstream order and budgets. Check every scratch result against global_heads. Keep failures to attain the joint training threshold.

The syntax test compiles all benchmark modules even when optional runtime tests are skipped.

The pretraining exclusion check normalizes base codes to uint8 and limits corpus generation to ten times the requested count. Abort on insufficient capacity.

Run `python spatial.py --out OUT`. Five global_heads panels, two exposure conditions, three objectives, two architectures. A two-level 1D U-Net with 16/32/64 channels and a residual CNN with dilations 1 through 16 use the same optimizer and checkpoints. Neither is a pretrained or profile-count model.

For the expanded cohort require BDGP6.46 primary_assembly arms and WBcel235 chromosomes with identical CDS and peptide coordinates. Store source_locus alongside the normalized chromosome key. Use the corrected cohort only.

For small block sets, exact_roles.exact(groups,seed) finds an intact assignment minimizing squared count errors within 80/10/10 tolerances. It returns None only if exact feasibility fails. Randomize witness ties without external scores.

Run `python clade_chrom.py --source EXPANDED --results CLADE --out OUT`. Historical clade.py chromosome labels are assembly units, including separate fly arms. This audit supersedes that interpretation. Use the exact witness on assembly units and whole fly chromosomes. The development split holds out chromosomes while ZSV always holds out families.

The [v0.5 transfer study](TRANSFER.md) fixes the simulation interventions and assay outcomes. Do not select by evaluation scores.

Run `k562_map.py --mpra K562_averaged.tsv --genome hg38.2bit --out MAP` with Biopython and ahocorasick-rs. Take 48,000 forward rows without looking at outcomes. Only unique full inserts on chr1–22/X/Y are retained.

Run `k562_assays.py --root RUN --out OUT` after mapping. Put map under RUN/map, upstream human_legnet under RUN/input/legnet, released ENCODE experiment JSON and accession.bigWig files under RUN/input. Use pyBigWig 0.3.30. Exclude old human intervals, source genes and chr22 before taking up to 16,000 records. Use the central 100 positions in insert orientation. Uncovered positions are zero with counts logged. CTCF uses the second lab for rescoring. ATAC uses replicates 2 and 3. MPRA uses the average of orientations once.

Run `new_domain.py --out OUT`. Keep 4096 training sources. The first 512 have distinct query descendants, half source validation and half target test. A 512-row reserve replaces excluded sources. Use 256 independent external target families. Sample 0/16/64/256 labelled supports uniformly or with 50% coverage of the rare observable. The shared slope is 2. A rare slope reverses from +0.65 to −0.65. Fit OLS, then apply a ridge update of strength four using support only. Cross family standard deviation zero or one with an optional nearest residual cache (aligned identity ≥0.55 excluding the first four positions). The aligned control assumes common coordinates. A record is excluded from training when its group reaches any fixed evaluation query. Report failed replacement budgets. This is a fixed-query intervention, not an 80/10/10 allocation.

Run `k562_split.py --source ASSAYS --out FOLDS`. Screen all inserts before fixing five panels of at most 1500 rows each. Unite direct hashFrag 7 hits scoring ≥45 on either strand, shared 31-mers or loci separated by <1 kb. Exclude components above 25 records. Use 20% external components by record and 80/10/10 development quotas. The candidate uses only development coordinates, 31-mers and hashFrag 7/25. Audit physical overlap or shared 41-mers separately. The broader metric partly shares the candidate definition.

K562 QC amendment before neural fitting. Primary CTCF is ENCFF682MFJ from ENCSR000EGM (Snyder), stored as chip_alt. ENCSR000AKO (Broad, ENCFF979PWH) reports insufficient read depth and is used only for rescoring. Both have warnings. ATAC ENCSR868FGK has moderate library complexity. Use ENCFF019IPA for training and ENCFF656ZKM for rescoring. Predict log1p(mean fold enrichment) and normalized shape in 100 central positions. Zero mass has no shape outcome. Use the same frozen panel and predictors for alternate assays.

Use `k562_train.py --root RUN --task mpra|chip|atac --out OUT` separately with RUN/assays and RUN/folds. MPRA uses the public human_legnet model.py at a20dbc7 with stem 16, channels 16/24/32, resize 2. ChIP and ATAC use bpnet-lite 1.1.0, tangermeme 1.8.0, 32 filters, four residual layers, trim 50, one unstranded output and no control track. CPU, AdamW 0.003, cosine decay to 0.0003, batch ≤64, train-standardized MSE with profile cross-entropy weight 0.2. Twenty epochs with fixed endpoint. Report full-role scalar metrics and profile Jensen-Shannon divergence in nats. These are compact fits on 200-base inserts, not published full-scale training recipes.

Run `python benchmarks/dna_leakage/k562_verify.py --root RUN --out RUN/replay` after fitting mpra, chip and atac. Compare saved predictions with the four role losses and final logs. Preserve the digest index of weights, predictions and histories on the analysis host.

Fetch Ensembl release 113 with `from nine_species import COHORT,fetch,Path; fetch(Path('RUN/vertebrates'),True,COHORT)` from the benchmark folder. Run `python nine_species.py --history V03 --inputs V04 --root RUN --out RUN/nine`. Quarantine previously used gene components on the full nine-species graph, identical first 100 residues, coordinate overlaps and shared canonical 41-mers, including the K562 assay library for 41-mers. Reserve one high-confidence one-to-one orthologue pair per component first, then within-species paralogues from unused components. Allocate up to five panels of 250 pairs per stratum, minimum five of 25, 20% external. Report the exact yield and audit changes in historical panel boundaries.

After new_domain, run `python domain_audit.py --source RUN/new_domain --out RUN/domain_parts`. Verify every saved query prediction against the manifest scores. Decompose the signed gap into changes due to retrieval on validation and external records, the change in domain on identical external families under the plain predictor, and source sampling. The target-domain test isolates transfer to related records. This diagnostic is exploratory.

Use Roman I through XXI and Y on GAculeatus_UGA_version5. Exclude unplaced JACDQR scaffolds.

Run clade.py on RUN/nine as source, with output RUN/nine_coding. Then run nine_contrasts.py --source RUN/nine_coding --out RUN/nine_effects. Pair 20 technical repeats by seed before giving each independent panel equal weight. Primary candidate combines protein edges with 7/25. Compare against both hashFrag 7/25 and 5/20. Other comparisons are descriptive. Positive reductions denote lower exposure, lower error or smaller gaps as labelled. Family code is a negative transfer control.

Run uncapped.py --root RUN --out RUN/uncapped after graph creation. Re-query any K562 survey records with 500 hits, allowing up to the database size in both orientations. Inspect the threshold-45 additions and invalidate results if any cross components.

The uncapped check writes Python integer counts. Ignore any output missing its manifest, including the first failed attempt.

Superseding K562 protocol. First use the original folds solely as the screening graph and name the validated cap audit uncapped_full. Run unique_loci.py --root RUN --out RUN/unique/assays. Check the reference orientation, activity and all four profiles at every repeated locus. Take the first representative in the frozen random order and retain the original graph closure. Only the subsequent unique panels count as primary.

Run k562_split.py with RUN/unique/assays and output RUN/unique/folds, then use RUN/unique for k562_train and k562_verify, linking input to RUN/input. The precomputed survey must match its digest. All candidate groups and assignment quotas are recomputed. Historical raw-row training is excluded.

Exploratory adaptation after unique replay. Run few_labels.py --root RUN/unique --out RUN/unique/few. Match averaged HepG2 and WTC11 on canonical inserts, checking orientation labels. Reuse the secondary ChIP and ATAC tracks as distinct transfer controls. Use the same support for all four fitted predictors, drawn from common training loci. Fit a residual offset plus a slope penalized by 4, with 0, 4 and 16 target labels, 20 nested draws. Report unsupported budgets, sparse validation and the support-mean null. Keep this experiment distinct from backbone fine-tuning.

Run nested_pairs.py --source RUN/nine --results RUN/nine_coding --out RUN/nine_small. Reuse clade.py and nine_contrasts.py for RUN/small_coding and RUN/small_effects. Select 32 development and eight external paralogue pairs per panel in original random order. The exact feasibility check tests the original bounds.

Run gc_diagnosis.py --source RUN/nine_coding --out RUN/gc_qc. Compare training and ZSV errors of both OLS and residual ridge with the training mean. Inspect shifts in observed GC3 and the correlation of the upstream and downstream segments within each panel. Do not select by ZSV.

Post hoc scale check after weak external activity prediction. Run mpra_scale.py --root RUN/unique --out RUN/unique/scale. Freeze each LegNet. Use 256 additional measured inserts per panel, one per component of size at most 25, disjoint across panels and excluded from the entire original analysis. Fit intercept and slope by least squares. The four methods share calibration loci within panel. Report the extra label budget explicitly.

The secondary laboratory and replicate are evaluated with the same primary training mean used for deployment. The audit reconstructs this baseline without using secondary labels to fit a center.

Run validation_choice.py --source RUN/new_domain --out RUN/choice. Secondary mechanism analysis on the same worlds. Fix uniform 64-label support, use nearest-source residuals on all records without the identity cutoff. Fit one clipped least-squares coefficient on a random half of source validation and score on the other half. Swap halves and average losses within world including the same test and ZSV queries. Use both family variances and both hashFrag references. Never select by test or external score.

Before generating new outcomes run confirm_choice.py --out RUN/fresh --choice RUN/confirm --workers 3 under single-threaded BLAS. Seeds 15050 to 15069 inclusive. Fixed 64 uniform labels, source validation cross-fitted residual weight. Primary comparison aligned55 vs hashFrag 7/25 when family SD is one. Require all 20 matched worlds, positive source training and external skill, and positive lower marginal 95% limits for both reductions in external MSE and mean absolute gap (paired world bootstrap, 20000 draws, seed 1393). Report family SD zero and 5/20 separately. The simulation tests the mechanism only.

The few-label script must run as a CLI. The target library reader checks equality of averaged labels across reverse orientations before matching.

After verified replay, run profile_check.py --root RUN/unique --out RUN/unique/shape. Independently compute squared SciPy Jensen-Shannon distances per normalized nonempty profile. Compare with mean normalized training shape and uniform, reporting the number of fits that beat each comparator.

See [request register](REQUESTS.md) for links between experiments and the project backlog.

tissue_data.py --root INPUT --hg38 hg38.2bit --mgi HOM_MouseHumanSequence.rpt --out tissue. INPUT contains mm10.2bit, hg38.refseq.gz and mm10.refseq.gz (UCSC ncbiRefSeqCurated.txt.gz), experiment JSON and accession.bed.gz from ENCODE. See tracks.tsv. Select the longest spliced NM transcript listed for each unique MGI pair by exact symbol and accession. Measure overlap of 300 bp oriented TSS windows with released IDR calls. Human chromosome 22 is excluded.

Run tissue_panels.py --root RUN --out RUN/panels with 0.3–0.5 as sibling directories. Require both MGI class and high-confidence Ensembl one-to-one orthology. Block nine-species graph components, canonical 41-mers and distances below 1 kb between windows. Sample one pair per block, reserve up to five panels of 1,000 pairs with one fifth external. The first 20% must be absent from prior family registries and K562 overlap checks. Prior families may occur only in development.

Run tissue_groups.py --source RUN/panels --out RUN/groups/PANEL/ARM --panel PANEL --arm ARM for each of five panels and naive, family, hf_w7_t25, hf_w5_t20. The graph sees both genomes in development, excluding all support and external families. Remove every source record linked to a target validation or test query and replace it in place from an independently checked reserve. Preserve the order, never backfill an infeasible arm with known relatives.

Capacity amendment before modelling. There were 327 eligible unseen components among 4375. Freeze five panels of 850 families each. Per panel take 60 new families for ZSV, 85 validation, 85 test, 195 for labelled support and controls, 170 for replacements and 255 other training families. Retain all original history screens. The source size is 425 including the 170 potential relatives.

See [cross-genome protocol](TISSUES.md). Run tissue_features.py --source RUN/panels --meme realistic_panel/raw/jaspar_vertebrates_meme.txt --out RUN/features with the archived JASPAR digest. ENCODE tests concern binary peak detection. These scores are not comparable to the 0.5 scalar enrichment losses.

Run tissue_fit.py --root RUN --arm ARM --out RUN/ARM after grouping. The fixed output array has eight columns. Single-task runs only update one four-output block. Shared runs optimize all eight outputs. Normalize covariates and outcomes on source training data only, upweight the first five low-dimensional features by 5, clip at 20. Match at the first training epoch when every standardized output MSE is at most 0.01. Evaluate clipped probabilities by Brier loss.

After 7/25, apply tissue_groups.py to hf_w7_t45 and hf_w7_t60 as secondary comparisons. Require the exact same FASTA in the exact same order. Group using the original processed hashFrag hits. The primary matched-source failure is specific to this replacement design.

Run tissue_adapt.py --root RUN --out RUN/adaptation. Use both unfiltered and annotation-filtered shared checkpoints, 10 AdamW updates on 16 or 64 fixed target families. Never select by target metrics. The labels for all four tissues of both assays are available for each support promoter.

Run `python tissue_small.py --root R --out R/small` after all six groupings. The minimum capacity at 7/25 across ten directions was 133. We locked the largest multiple of 25 within that capacity before fitting this separate screen. Reuse an identical random ordering of all 595 possible sources per direction, the primary queries and the shared model. This changes exposure and selection relative to the 425-source stress test.

After adaptation and the reduced screen run `python tissue_replay.py --root R --out R/audit6 --alloc R/allocation`. It checks coverage and eligibility, detects cross-panel component reuse and reverse-complement 41-mers, compares checkpoint epochs against full training histories and recomputes errors from predictions for every condition. The output separates organs and includes each source mean and external prevalence.

`python tissue_aux.py --root R --out R/auxiliary` reproduces the auxiliary information control on exposure and family deletion. Paired starts, a permutation of the four auxiliary labels together within training and identical stopping rules keep output count and tissue covariance fixed.

`python tissue_regularize.py --root R --out R/regularize` fits each shared model for 250 epochs. Change only dropout (0.30) or weight decay (0.50). Reproduce the reference predictions exactly. Use every fifth checkpoint and minimize the mean of all eight Brier scores on the 195 independent source validation records or the ordinary 85 target validation records. The latter uses target labels and may see training relatives. Keep this exploratory follow-up separate from the primary matched zero-label experiment and the earlier synthetic leave-one-out audit.

`python tissue_diagnostic.py --root R --out R/diagnostic` records each pair of tissue and direction, including unused target support at matched zero-label training. The diagnostic expands the Brier score into outcome variance, squared mean error and prediction variance minus twice the covariance. None of these terms are used to refit. AUROC counts ties as one half.

Run `python tissue_select.py --root R --out R/selection` after the regularization, grouping and reduced screens. Select the epoch for each assay separately from the first 50, with common seeds. Use the source development set for zero target labels, or the ordinary target validation set as an explicitly labelled sensitivity. For this post hoc control the source skill is one minus source development Brier divided by the error of training means on that set. Disclose conditioning on a selection criterion.

For the subsequent adult cohort audit use `python adult_coordinates.py --root INPUT --out coords`. Download ATACseq_Matrix.zip from [Figshare 7358885 v1](https://doi.org/10.6084/m9.figshare.7358885.v1), the three UCSC bigZips chromosome-size files and the two corresponding liftOver chain files named in DIGEST. Interpret intervals provisionally as zero-based half-open mm9. Record bounds conflicts for mm9, mm10, mm39 and separate forward, reverse and chromosome failures. Treat the two columns per sample as technical replicates. The [study](https://doi.org/10.1038/s41597-019-0071-0) reports counts on a merged list of accessible regions. This material is excluded from draft 0.6 and cannot be substituted for an organ-specific IDR label.

The cross-platform adult matrix audit uses ASCII with LF for the mapped table and ten decimal places for descriptive correlations. Raw counts and reciprocal coordinates retain their full integer precision.

For the pooled 0.7 follow-up use `python tissue_pool.py --root R06 --source human --out R07/human` and repeat for mouse. Retain all original target queries. Hold out source chromosome 1 and 150 random nonquery source families before sampling. The chromosome comparison uses nonquery source promoters on chromosome 1. Randomize all remaining source candidates, then select 1,500 in order after screening them against target validation and test. Freeze a reduced size at the largest multiple of 25 within the minimum 7/25 capacity across both directions. The original data are reused.

Run `python tissue_population.py --root R06 --groups R07 --out R07/population` after both tissue_pool runs. Fit shared networks with five technical seeds, save first and last epochs and select per assay from epochs 1 through 50 solely on the 150 random source validation promoters. Measure validation-selection bias on the same set. Source chromosome 1 and ordinary target validation remain unseen during selection. Keep the 300-family external set and the unused support separate. The pooled run is descriptive and uses no independent replication units beyond the original panels.

Run `python tissue_reallocate.py --root R06 --groups R07 --out R07/reallocate` after population. Each seed from 155400 through 155419 ranks the complete source pool once per direction. Compare the first 550 eligible examples under annotation and 7/25. Freeze network seed 15520 and select on the source validation only. Keep both assays and all three checkpoint policies. The 555 eligible human sources under 7/25 allow very little membership variation.

See [new-family protocol](NEW_FAMILIES.md). In external_tissue.py run inventory --base BENCHMARK_RUNS --out inventory.tsv on the earlier snapshots. Run candidates --root INPUT --hg38 hg38.2bit --mgi HOM_MouseHumanSequence.rpt --genes inventory.tsv --out candidates with the tissue_data inputs. Then freeze --base BENCHMARK_RUNS --source candidates --out external. No new donor or pretraining independence is assumed.

For the frozen encoder screen use the NT-v2-50m multi-species snapshot 81b29e5786726d891dbf929404ef20adca5b36f1 from InstaDeepAI/nucleotide-transformer-v2-50m-multi-species under R08/input/nt with model.json recording name, commit and weights SHA-256. Run `python frozen_tissue.py --root R08 --out R08/nt --encoder nt` and repeat with --random and a fresh destination. The input consists of CLS and 50 nonoverlapping six-base tokens. Mean-pool the 50 sequence states and average both strands. No outcome enters this step. Pin transformers 4.48.3.

Re-fetch the pinned snapshot for a digest mismatch and compare to the immutable revision before correcting a pin. No encoder outputs from a failed digest check are used.

For Caduceus-PH pin kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16 revision b0477522ac5d044ad03578aa724ec8e4bdbd405b under input/cad. Use frozen_tissue.py --encoder cad --batch 16 with and without --random. The CPU adapter uses transformers 4.48.3 MambaMixer with tied bidirectional projections and RMS normalization. The optimized scan compiles with g++ and OpenMP. It is checked against the slow reference using the same weights, both directions, 16 layers and random token inputs. Pool both strands before the downstream head. The random-weight network uses the same dimensions, sharing and state parameterization.

Run `python external_fit.py --root R08 --model tissue_mlp --out R08/tissue_mlp` for the fixed new-family cohort. The experiment replays all 20 allocation seeds and includes an unfiltered arm plus GC-matched family deletion. Each model retains both final and source-selected weights, full Brier trajectories, predictions, indices, training prevalence, exposure and skill diagnostics. Require all four tissues to be informative to report a mean AUROC. Keep the 0.7 pool assignments and their capacity failures.

The Caduceus adapter crosses from batch by channel by position tensors into a scan with explicit batch, length, width arguments. The native regression uses 31 positions and 512 channels, followed by a full-stack check before each extraction.

Run external_boot.py --root R08 --out R08/fixed for 10,000 paired family bootstraps at fixed fits. Repeat with --refit --workers 16 --out R08/refit on Linux with one BLAS thread per worker. For each of 999 draws bootstrap complete components via Poisson(1) multiplicities across train, epoch selection, evaluation, assays and directions. Rechoose one of the 20 locked source orders and refit the same initialization, including scaling and source-based epoch selection. Both intervals condition on the feature representation, eligibility and ENCODE experiments. Never treat resampling as a new donor or tissue.

Run `python external_alignment.py --root R08 --out R08/similarity` against all 8,500 old 300-base windows. Require disjoint gene, family, MGI and component IDs. Flag individual alignments at 80% identity over 240 query bases or 90% over 150 using blastn with both strands. A clean screen does not imply absence of every distant relationship.

Frozen exports use nt_pre, nt_random, cad_pre and cad_random. Run external_fit.py for each model nt_pre, nt_random, cad and cad_random with output R08/heads/MODEL. Run external_heads.py --root R08 --out R08/interactions. Use source-selected heads at allocation 155400 and retain the terminal checkpoint. Report the solo minus joint change in signed optimism from family deletion to random exposure or 7/25. Mark comparisons unusable if any contributing cell fails the skill gate or source skills differ by more than five percentage points.

`python external_nohits.py --root R08 --out R08/nohits` scores the selected MLP checkpoints after removing all external components containing any match at E-value 1e-4 or below, independent of the primary length and identity thresholds. Reuse the paired resampling streams. The interval columns always refer to 7/25 minus annotation and are repeated for lookup.

Run external_calibration.py --root R08 --out R08/calibration on selected mouse-to-human CTCF checkpoints. Cross the original 20 source orders with 20 seeds 156700 to 156719 drawing 64 target promoters from the disjoint support pool. Fit a per-tissue nonnegative affine slope with unit penalty toward slope one, clip to [0,1], compare with source and support means. Treat this as post hoc few-shot analysis. PAV scores describe the original forecasts only.

Use external_head_boot.py --root R08 --model MODEL --out R08/boot_MODEL --workers 8 on each fixed feature set. For sensitivity rerun the 155400 allocation in 199 paired Poisson family draws with network seeds 156800 through 156998. Train all shared and single models on identical resamples and reselect epochs from source validation. Only aggregate fits and contrasts persist for these secondary runs. This pilot conditions on the feature snapshot and a single source allocation.

Run external_sixty.py --root R08 --out R08/sixty. Reuse 7/60 eligibility from R07 and 20 frozen source orders, with the original 550 training size. Use 10000 paired family draws for the selected 7/60 minus annotation contrast only.

Run external_context.py --root R08 --out R08/context. Both reference and query windows widen symmetrically at the original 300 bp midpoint. The zero and 128 bp shift columns are coordinate exposure scenarios. No extended sequence is used and no pretraining or homology clearance is inferred.

Use matched_protocol.py --root R08 --out R08/matched after both frozen encoder screens. It verifies all 90 ordered assignments, cross-role flanks and training histories. Width, scoring, optimizer, normalization and exposure scope are protocol declarations. The unknown pretraining status is a conservative common ceiling. Effective receptive field and FLOPs can differ. This checks supplied settings, not model internals.

Use external_strata.py --root R08 --out R08/strata. For naive source sampling, bin maximum recorded hashFrag candidate scores and family exposure separately. Compare the same query across training orders. Positive contrasts indicate lower error with a relative. The extra adjusted contrast subtracts each order's ZSV error before differencing. Its crossed family and order weighting conditions on the original ZSV cohort.

Run external_swap.py --root R08 --out R08/swap --workers 6. Include every test promoter with a relative in the permitted source pool. Replace one GC-matched family-eligible control with that relative while keeping 549 examples, initial weights and source evaluation set identical. Resample a fresh background per query using seed 1578 plus its index. Both the single and shared networks reselect their own epochs.

Read [EVIDENCE.md](EVIDENCE.md) and run python registry.py --references for the task-to-model map. Only --list enumerates runnable experiments. The references track published protocols without claiming local execution.

Run reference_matrix.py --data ARTICLE/data --out coverage.tsv from the local 0.8 aggregate archive. Count rows in the synthetic matrix, coding panels, primary K562 outcomes and joint promoter readouts (425 matched or 550 source-selected). This ledger is scoped to these panel protocols. Failed split counts are repeated across model columns. No score implies neither success nor failure of an untested model. Auxiliary and separate head analyses remain in their experiment-specific exports.

For each of nt_pre and cad run external_extend.py --model MODEL --root R08 --out R08/extra_MODEL --threads 4. Check nine reference windows, retain only the 1926 additional inputs. Then run external_swap.py --root R08 --model MODEL --out R08/swap_MODEL --workers 4. The design and seed are those of the original explicit-feature replacement analysis. Pretrained encoders alone enter this extra screen.

Run external_composition.py --root R08 --out R08/composition after the frozen PH extractions. Compare GC, GC plus CpG, strand-pooled 4-mer counts, both PH representations, and each representation after removing training-fitted linear GC and CpG components. Zero-pad short inputs to 256 columns for identical initialization. These are exploratory joint readout controls with five supervised seeds and one frozen encoder per condition. They do not prove which features the encoder uses.
For #1580 keep R08 intact. Repeat frozen_tissue.py --root R08 --encoder cad --batch 16 --threads 16 --random --seed S --out R09/cad_S for S in 15800 and 15801. Run external_composition.py --root R08 --extra R09/cad_15800 R09/cad_15801 --out R09/composition. The unnumbered cad_random denotes seed 1559. Compare the three encoder means over the same five downstream initializations at order 155400. A draw changes weights, never the number of independent validation families.
For compiler-free x86-64 nodes, on a compatible build host run python caduceus_cpu.py --out R09/scan. Export DNA_SCAN16_DIR as that shared directory and DNA_SCAN16_SHA256 as the printed digest in the Slurm script. Use a trusted build directory. The manifest records flags, compiler version, source and binary digests. Each worker verifies its private copy and repeats the full-stack numerical test before feature extraction. Local compilation remains the default.
Read [the prospective ATAC protocol](REPLICATION.md) before selecting any further donor or family. Record feasibility losses before looking at outcomes.
For #1543 run python atac_inventory.py --root R09/input --out R09/tracks on the pinned public ENCODE search result all.json and terms.json (SEARCH and TERMS in the module) and /experiments/ACCESSION/?format=json snapshots listed in atac_inventory.json. Missing and changed responses fail verification. Search all released ATAC experiments, retain only uniform adult stage, then inspect full records of adult mouse tissues and human ontology matches. Check ontology identifiers on detailed records. The separate adult primary-cell screen uses only IDs shared after experiment QC. This is an upper bound before additional donor and output-level checks. Never infer donor replication by counting multiple files from the same biological replicate.
Run python replication_capacity.py --root R08 --out R09/capacity.tsv before acquiring new outcomes. The ceiling counts distinct gene graph families, including all gene biotypes represented in inventory.tsv. An available pair need not be unique, mappable or independent. One merged block can contain several gene families. Removing every screened candidate is a stricter sensitivity than excluding only the assigned external families.
See [the separate liver protocol](LIVER.md). Run python liver_screen.py --root R09/geo --out R09/liver.tsv to verify the two GEO series and summarize adult sample eligibility before inspecting peak data.
Use python liver_lift.py --root R08 --builds R09/lifts --out R09/coordinates. Input chains are the four pinned UCSC goldenPath/BUILD/liftOver files. Retain only a single uninterrupted block covering the full input, with no competing aligned segment, chromosome change, failed inverse or overlap. For sequence verification repeat with --sequence and --out R09/verified. Use hg19.2bit and mm9.2bit from UCSC goldenPath/BUILD/bigZips and pin their sha256sum receipts at R09/BUILD.sha256. Compare the entire oriented sequence. Export individual failures. These role counts describe the old panel labels, not the capacity of a new source allocation.
Run python fold_exposure.py --root R08 --regions BED_DIR --hg38 hg38.2bit --mm10 mm10.2bit --out OUT. Use [the BED files](https://github.com/calico/borzoi/tree/5c9358222b5026abb733ed5fb84f3f6c77239b37/data) named sequences_human.bed.gz and sequences_mouse.bed.gz referenced by [the public fold utility](https://github.com/google-deepmind/alphagenome/blob/main/src/alphagenome/data/fold_intervals.py). Combine the FOLD_1 assignment from the [FAQ](https://github.com/google-deepmind/alphagenome/blob/main/docs/source/faqs.md) with the input and scoring widths in the AlphaGenome 2 paper. The code only reconstructs potential coordinate exposure, without consulting model predictions.

Interpret center_train as any contact of the original 300 bp query with a reconstructed 1,048,576 bp training input. input_train expands the query around its own center, and input_train_shift also buffers training by 1,024 bp. Separately, assign a native fold4 anchor whose central 196,608 bp span contains the whole query. Reject anchors overlapping training windows including possible shifts, retained fold3 validation windows or chromosome boundaries. Choose the closest eligible anchor, breaking ties towards the lower coordinate. Count each connected interval group once and exclude groups crossing study roles. The ordinary_clear and history_clear columns instead allow any passing anchor and additionally require separation from centered, equally expanded old validation and test queries or all earlier promoter panel rows respectively. These scenarios are separate from grouping native anchors. The projection cannot verify specific teachers, auxiliary conditioning, distillation data or distant homology. Prior annotations and donors remain previously viewed.
Use context_roles.py extract --root R08 --hg38 hg38.2bit --mm10 mm10.2bit --out R10/flanks followed by context_roles.py audit --root R08 --inputs R10/flanks --out R10/context. Keep the 300 bp labels fixed. The 2,114 bp input and 128 bp symmetric sensitivity are coordinate scenarios. The buffer covers every intervening shift. Require the exact oriented original center, filter out unresolved inputs and check both strands. Combine families, MGI, frozen blocks and overlapping inputs. The second stage adds exact 41-mer links over all retained bases, including low complexity. Any old promoter panel member in a connected component disqualifies that component for ZSV. Remove components touching multiple evaluation roles. Remove the entire evaluation pool from eligible sources by component. Keep the first representative per component in frozen role order. These are conservative role capacities, before running a new splitter or learning a readout. They do not address every historical sequence or every pretraining stage.
Run context_contacts.py --root R08 --inputs R10/flanks --roles R10/context --out R10/contacts. Compare the resolved external windows directly to all resolved earlier panel windows, separately for 41, 81 and 151 contiguous identical bases on either strand. Keep the 41-base transitive quarantine fixed. Additional lengths and prevalence of a shared 41-mer in at least ten distinct prior windows are descriptive only. A path can include a family or interval link. The direct contact may involve a prior evaluation example, so these frequencies do not estimate leakage effects.
Run replay_drift.py --original R08/composition --laplas R10/heads_laplas --griffin R09/retry/composition --again R10/heads_griffin --out R10/drift. Use frozen features, full-batch deterministic CPU operations with two threads and a single BLAS thread. Match original 560 rows by identity on laplas and all 880 on griffin. Require equal order and role membership from each NPZ. Report exact replay separately from maximum and median absolute deviations and changes of selected epoch or skill decision. Compare all 880 rows across machines. The two platforms can differ in instruction sets and numerical libraries. Do not select a machine by validation performance.
Use the 17 candidate rows of the registered R09/liver.tsv. Fetch each public GEO peak file using its HTTPS mirror with the same path as the FTP URL, save as GSM_ACCESSION.bed.gz under R10/liver_peaks and verify liver_peaks.json. Run liver_panel.py --root R08 --meta R09 --files R10/liver_peaks --out R10/liver. Require one sample per adult human and two technical replicates per mouse, verified against Sample_description. Exclude all members of every affected mapping block. The archive uses 255 only as a missing sentinel. Check each sample before averaging. The original source candidate lists remain frozen before removing ineligible blocks.
The liver eligibility screen excludes every block with any chrX member on either side because the human assay used autosomal alignments. Keep the missing-chromosome check for every remaining input. See the dated capacity amendment in LIVER.md.
Run liver_fit.py --root R08 --panel R10/liver_auto --out R10/liver_fixed. Read the dated amendment in LIVER.md. All readouts use 261 columns after padding, featurewise training-only standardization, a single probability and identical seeds. Score the mean squared error against individual binary observations, not against an averaged target. Test ranking per library, then average equally within and across donors. The output includes an attempts ledger, per-library diagnostics, both checkpoints, predictions, assignments and trajectories. Keep missing capacities in the denominator.
Run liver_refit.py --root R08 --panel R10/liver_auto --out R10/liver_refit --workers 6 on Linux. For 199 draws change source order, resample entire blocks within strata of identical membership across roles, directions and methods, and retrain from a fresh shared seed. Keep all nominal role sizes. A singleton stratum stays fixed. Rechoose the checkpoint on the resampled source validation. Separately exclude one biological unit at a time at the original 525 allocation and both seeds. The same donor is removed from training and scoring in the appropriate directions. Use one CPU thread per process. Report technical feasibility, failed gates and selection sensitivity separately from interval estimates.

## Independent source screen, 0.11

Follow [the single-relative protocol](REPLICATION.md). Fetch the 29 December 2026 [NCBI Gene archive](https://ftp.ncbi.nlm.nih.gov/gene/DATA/) files gene_orthologs.gz and GENE_INFO/Mammalia/{Homo_sapiens,Mus_musculus}.gene_info.gz into R11/input. The live files change. Use the pinned snapshot and the original MGI, RefSeq and inventory dumps. See [NCBI's orthology policy](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/policies-annotation/ortholog-calculation/).

~~~sh
python "$B/independent_pairs.py" extract --snapshot "$R11/input/gene_orthologs.gz" --out "$R11/input/pairs.tsv"
python "$B/independent_pairs.py" audit --ncbi "$R11/input" --mgi "$R04/input/HOM_MouseHumanSequence.rpt" --inventory "$R08/inventory.tsv" --candidates "$R08/candidates/scores.tsv" --tissue "$R06/tissue/scores.tsv" --base "$R06/panels/scores.tsv" --external "$R08/external/scores.tsv" --refs "$R06/input" --out "$R11/orthology"
~~~

Collapse reciprocal records and require unique partners in both species. Use only protein-coding pairs with eligible NM transcripts in the original reference snapshots and one chromosome/strand per symbol. Human chromosome 22 remains excluded by the longitudinal protocol. Connect the legacy nine-species family IDs to NCBI GeneIDs via Ensembl cross-references, exact species-specific symbols, MGI class identifiers and all human–mouse NCBI links. Preserve transitive paths through excluded candidates. Remove all prior used or screened components. Separately exclude links to the larger historical tissue candidate list. Veto a focal synonym matching a historical official symbol within species without using ambiguous synonyms as positive evidence. Report whether survivors have any link to even the unused inventory. These filters can discard true new pairs. Unmapped families, transcript provenance, physical overlap, sequence similarity, teacher exposure and donors still require checks before declaring independence. Record old candidate overlap separately from actual development-set membership.

### Retrospective linkage sensitivity

Run identity_paths.py with the independent_pairs.py audit arguments except --refs, writing to a new R11/paths directory. Trace every connection to the previous panel. The prior_block flag marks a connection found before joining the historical block labels. A stable_path avoids symbol vertices but can include historical blocks and indirect family links. Omission applies to the whole linked external component, whether the old relative was ever selected or not.

Run python "$B/identity_rescore.py" --root "$R08" --liver "$R10" --mapping "$R11/paths/groups.tsv" --out "$R11/rescore". Check all stored ZSV losses and signed gaps against the original tables, including the omitted-donor and resampled runs. Recompute the held-out skill check after exclusion. Keep draws paired and retain each bootstrap multiplicity. Distinguish contacts to realized training, source selection, ordinary validation and test. This is a fixed-prediction sensitivity for tissue heads, composition controls and the liver series. It cannot change a training or selection decision. The bootstrap still uses the original sampling strata. Rebuild future splits and resampling units with the expanded graph.

### Coordinate capacity before assignment, 0.11

Run python "$B/fold_capacity.py" --regions BED_DIR --refs "$R06/input" --hg38 hg38.2bit --mm10 mm10.2bit --base "$R06/panels/scores.tsv" --external "$R08/external/scores.tsv" --coordinates "$R11/orthology/coordinates.tsv" --out "$R11/fold". Apply the existing FOLD_1 train, shift and validation guards and require full containment of a 300 bp target in the scoring interval. Count the largest possible number of nonoverlapping 1,048,576 bp test inputs covering eligible promoters. Check earliest-finish packing against dynamic programming. Compare the public fold guard alone, possible contact with all 9,076 earlier 300 bp inputs and a sensitivity expanding every historical input to the same long context. These are geometric upper bounds for the pinned TSS policy. Neither the broad promoter pool nor the ten strict candidates have verified teacher independence.
For the additional sensitivity, repeat identity_rescore.py with --additional and a fresh destination. Check both assays and directions of all 999 paired MLP refits at 7/25, plus both checkpoints of all 20 fixed orders at 7/60. Keep the primary and secondary thresholds separate.

### Expanded liver refits, 0.11

Use liver_refit.py --root R08 --panel R10/liver_auto --graph R11/paths --intervals R09/verified/intervals.tsv --out R11/rebuild --workers 6. Keep the 525 source order, unchanged role assignments where possible and the exact same seeds as in the liver sensitivity. Drop expanded groups containing failed assembly mappings or missing chromosomes. Remove contacts to all 8,500 old records from ZSV. Retain the first representative in each role and eligible list in archived order. Reject any overlap among evaluation roles. Remove relatives of the selection set in all arms. Further exclude relatives of ordinary validation and test only in the family arm. Preserve the two original hashFrag eligibility screens, which can conservatively remove more than strictly necessary. Use the same ordered source permutation for all three filters. Verify all budgets and grouping constraints before fitting. Regenerate membership strata and train the paired 199 draws from scratch. Draws 199 to 228 leave one donor out, and 229 and 230 repeat the original unperturbed order with both starts. This is post hoc and conditional on previously inspected data.

### Reciprocal tissue retraining after graph expansion, 0.12

Apply the 0.8 primary mouse-to-human ATAC and human-to-mouse CTCF questions to the previously reviewed tissue panel. Run python "$B/tissue_rebuild.py" --root "$R08" --mapping "$R11/paths/groups.tsv" --out "$R12/primary" --workers 6. Keep the 300 bp inputs, 550 sources, 150 selection, 425 validation and 425 test records. Exclude ZSV groups touching any of the earlier 8,500 records, keep the first representative per expanded group and remove selection relatives from all source eligibility lists. Preserve hashFrag 7/25 and 7/60 eligibility and remove ordinary target relatives in the family arm. Use 20 original source orders with initialization 15520 and the original MLP feature scaling, 50 full-batch AdamW epochs and per-assay source validation selection. Keep the earliest minimum and the last epoch. Random and GC-matched selections are controls.

Use the same 10,000 paired fixed-prediction Poisson resamples across directions and assays. Separately refit 999 times using the old source order schedule and common bootstrap multiplicities within expanded group membership strata across all four filters and both directions, preserving role sizes. This changes the sampling scheme relative to 0.8. The primary evidence still requires both lower 0.0125 quantiles to exceed zero in both analyses, alongside useful prediction. Report skill failures without dropping them. These are exploratory sensitivities on inspected outcomes. Preserve each archive of states, indices, trajectories and predictions in the run directory.
For the random controls run external_extend.py --root R08 --model M --out R12/extra_M --threads 4 for each of cad_random and nt_random. The same initialization (1559), pooling, two strands and input length as in the original encoder are required. Verify that every added ID belongs to the exact source-pool complement. Check interleaved original controls and never overwrite available vectors.

### Head matching on complete source pools

Run python "$B/reciprocal_heads.py" --root R08 --mapping R11/paths/groups.tsv --extra R12 --model M --workers 4 --out R12/heads_M for gc_cpg, tissue_mlp, cad, nt_pre, cad_random and nt_random. For a retry pass the parent of the successful extra_M folder. Use the same positions and order across all arms. The reference analysis in tissue_rebuild.py preserves the original 261-column scaling. This separate architecture comparison standardizes all covariates using training records, pads to 512 columns with zeros and uses the same eight-output readout, 128 hidden units, AdamW settings, 50 updates and seeds. Padding equalizes nominal shape and initialization, not the number of informative covariates. Only four output losses are active for single-assay fits. Joint fits train on eight and select the checkpoint separately per assay on source validation.

Repeat the 20 original orders at seed 15520. Separately change the supervised initialization to 156800+j on the first 199 paired reallocations with retraining. Within each draw and encoder compare single-assay minus joint changes in external Brier loss, signed optimism and absolute gap between the comparison arm and the family arm. Use the earlier 0.05 source validation skill caliper separately in both arms. Assess eligibility across all four fits including target validation, test and external gates. Report all fits and a descriptive matched sensitivity. An interaction between splitting and joint prediction can reflect both composition and exposure. The original weights and assays have been inspected.
For PH extensions on workers without g++, set both DNA_SCAN16_DIR and DNA_SCAN16_SHA256 before launching the job. The 0.12 run reused R09/scan with manifest SHA256 1a9236d74ee85e934e1f39935dbc81a4ce8e748a3c6198c9cf2283b6e7880633. The extension preflight verifies the manifest before creating a destination. The adapter verifies its source and shared object on installation. Record a failed launch separately and rerun into a fresh path.

### Post hoc CTCF transfer calibration on expanded groups

Run python "$B/reciprocal_calibration.py" --root R08 --mapping R11/paths/groups.tsv --primary R12/primary --out R12/calibration. Focus on the mouse-to-human failure from 0.8. Restore the selected joint MLP checkpoint at each of the 20 source orders. Recheck stored predictions and epochs before scoring. Report the train-mean reference, raw Brier, mean AUROC, squared mean bias and the diagnostic isotonic decomposition per tissue. Never use an evaluation-fitted mapping as a forecast.

The source-only comparator fits a monotone affine rule on the original source selection set. This reuses the epoch-selection examples. For a separate few-shot sensitivity, reserve one human representative per expanded group outside every possible mouse source, selection and evaluation role. Use identical nested samples of 8, 32, 64 and 128 from each of 20 permutations (156700--156719) for every filter and order. Fit a per-tissue mean shift and the original nonnegative affine correction with slope shrunk toward one. Clip probabilities to [0,1]. Compare against the corresponding support means. Report all support sizes and losses without selecting by target test or ZSV. The four tissues are equally weighted. The 400 crossed fits per filter and size are not 400 independent biological studies.

### Individual tissue checks (#1568)

Run `python reciprocal_outputs.py --root $D --archive $R/heads_cad --out $R/outputs_cad` for each matched model and `primary`. Reopen every selected forecast, check the full ordered assignment and original five-role scores, then evaluate tissue-specific Brier and rank skill. A one-class role has undefined AUROC and cannot pass the ranking check. Retain all outputs when summarizing performance.

### Quantitative assay inputs (#1548)

Recreate the input manifest with `python profile_inputs.py --metadata $METADATA --out new.tsv` from the exact 16 archived experiment JSONs behind `tracks.tsv`. Compare to `profile_inputs.tsv` before use. From a fresh output directory run `python profile_inputs.py --root $D --out $PROFILES --index $SLURM_ARRAY_TASK_ID` for 0 through 27. Use bounded parallelism. Each temporary alignment is size and checksum verified. Keep replicate-level, unshifted, aligned 5′ end counts in the sequence orientation. Both ends contribute in ATAC. CTCF is single-ended. Do not equate these with fragments, bias-corrected activity, or normalized quantitative labels. `mapped` is an index statistic before the additional record filter.

### Quantitative panel checks (#1548)

Run `python profile_panel.py --root $D --profiles $R/profiles --out $NEW --partial` while the series is running. This validates every finished record and records the missing set. It cannot produce targets. Once all 28 records are available, omit `--partial` and supply a fresh output directory. The complete panel checks the exact library, biological replicate, extraction policy, assembly, cohort, ordered indices, checksum, nonnegative integer counts and totals before aggregation. See `QUANTITATIVE.md` for the evaluation contract.

### Frozen NT initialization sensitivity (#1603)

Before inspecting new readouts, fix random encoder seeds 160300–160303. The earlier seed 1559 and pretrained checkpoint are separate anchors. Retain the 0.12 primary comparison on mouse-to-human ATAC with family exclusion and the joint readout. Use all arms and both directions as sensitivities. In three fresh processes run `nt_seed_audit.py encode`, `diagnose`, `fit` with `--root $D --mapping $P/paths/groups.tsv --baseline $R --seed $s --folder $Q/features_$s --workers 4`. Supply `--out $Q/diagnostics_$s` or `--out $Q/heads_$s` for the latter two. For 1559 and pretrained run only diagnose. Use `reciprocal_outputs.py` on each new head grid. No encoder seed selection.

Use the exact original pooling, 300 bases and both strands. Report total variance, leading covariance share and exp(entropy of covariance eigenvalue fractions) on each fixed training set before and after scaling. A ridge probe with unit penalty measures GC and CpG recovery on source selection relative to training means. Freeze predictor training, checkpoint selection and all bootstrap assignments. Summarize the 199 matched refits separately by encoder seed. Neither seed count nor refit count is a count of independent families. End-to-end optimization is a different experiment.

### Quantitative scoring (#1548)

`quantitative_metrics.score` takes one tissue, its level and shape forecasts and the five ordered role indices. Run it on selected and last forecasts. Level MSE includes zero-end windows. Shape uses Jensen–Shannon divergence in nats, excludes only empty shape observations, and includes coverage counts and null losses by stratum. A missing shape comparison or constant-rank level cannot pass the corresponding check. Select each output from its own source loss trace with `select_epoch`. Reserve `matched` for secondary skill-matched comparisons.

### Quantitative readout fixture (#1548)

The `quantitative_fit.fit` kernel uses the same pinned BPNet-lite layers as the K562 comparison. The adapted count layer predicts eight standardized levels. Profile logits preserve 300 input positions, then pool probability mass into 30 bins per strand. The GC/CpG comparator uses a 32-unit MLP. Both use the same source-only training scales, 20 epochs of AdamW (0.001, decay 0.01), batch 55, and equal-weight mean standardized squared error plus per-covered-window profile cross entropy. The same initialization and ordered minibatches are reused across supervision modes. For each endpoint and tissue store the earliest source validation minimum, the last network, per-epoch history for all roles, and the forecasts. An entirely empty source validation profile has no selected checkpoint. The caller must enforce full graph and window isolation, verify input hashes and register each run. Run `python -m pytest -q tests/test_quantitative_fit.py` in the pinned BPNet-lite environment.

### Assignment replay before quantitative training (#1548)

`python quantitative_grid.py --root $D --mapping $P/paths/groups.tsv --reference $R/heads_nt_random --out $NEW` validates every full window and all 1,792 ordered assignments before loading outcomes. $R is the 0.12 run. To fit one cell after the complete series passes profile_panel.py, add `--targets $COMPLETE --slot 0 --source mouse --method family --arch bpnet_lite` and use a new output directory. Both assays and the joint mode are always paired. Slots 0–19 are fixed orders, 20–218 are the archived paired refits. Keep the 7/25, 7/60, family and naive arms for each slot, plus family_gc only for fixed orders. Repeat with gc_cpg. If the selected epoch is last, one row carries both flags. If no source profile was available, only the last row is retained with selected_available=0. Never infer a successful selection from that fallback.

The full-budget smoke test in tests/test_quantitative_control.py uses two artificial composition regimes, each with a preset scalar level and orientation distribution. It requires lower mean loss on validation, test and external roles than the training-derived baselines and at least six of eight passing outputs per endpoint at the source-selected epochs. The eight copies exercise the output channels and carry no independent biological evidence.

### Replicate agreement before interpretation (#1548)

Once the complete series passes profile_panel.py, run `python profile_replicates.py --root $D --profiles $R/profiles --targets $COMPLETE --out $NEW`. This is a measurement diagnostic across the original promoter panel per species. It checks every input against the assembled library inventory. Report the 13 within-analysis replicate pairs and five single-library tracks separately. Counts include all windows, shape divergence requires signal in both replicates. The lower raw coverage determines the pair stratum. Never rank models or filter assays by these diagnostics.

### Result publication (#1605)

Use a Git checkout, including a linked worktree, so the benchmark can record the source revision. An archive without Git metadata cannot identify that revision. `zsv.save` checks provenance before publishing the score pair. It stages both files under the destination, creates the complete score file without replacing an earlier result and publishes the manifest last. These operations use same-volume hard links. An interrupted writer may leave a score file without a manifest. Treat that directory as incomplete, keep its evidence and use a new destination. Verify the manifest and score digest before consuming any result.

### Matched NT-v2 training pilot (#1524)

Use the isolated worktree. `CUBLAS_WORKSPACE_CONFIG=:4096:8 python nt_transfer.py --root $D --mapping $P/paths/groups.tsv --baseline $R --source mouse --out $W/transfer_mouse` and likewise human. One scheduled CUDA device per direction. Slot 0 only, fixed order 155400, initialization 1559 for the encoder and 15520 for the head. All 24 fits per direction pair family and 7/25, single-assay and joint supervision, random and pretrained initial weights, frozen and end-to-end optimization. The primary mouse-to-human ATAC and human-to-mouse CTCF results are exploratory under one training order.

Each input is exactly 300 bases. Mean the 50 token positions without CLS and both strands. A parameter-free per-example layer normalization accommodates representation drift. Use the same 128-unit ReLU readout with eight slots throughout, 20 epochs, batch size 25, 440 AdamW updates (readout 0.001, trained backbone 0.00003, weight decay 0.01). Train on source-standardized binary outcomes, select earliest minimum source-validation Brier separately per assay, keep last predictions and per-tissue checks. Compare only within this protocol. The frozen arms are new controls with different budgets and representation scaling from 0.12. End-to-end optimization excludes the unused masked-language-model decoder. Prior corpus exposure remains unresolved. A repeat on new families would be needed for confirmation.

### Paired adaptation audit

From a clean Git checkout run `python "$B/nt_transfer_audit.py" --root R08 --mapping R11/paths/groups.tsv --baseline R12 --pilot R14 --out R14/audit` after both directions finish. Keep the two transfer folders and their training configuration intact. Use the same PyTorch build for both directions. The pilot uses a separate PyTorch 2.9.1 CUDA 12.6 build for Pascal hardware, checked against the original frozen representations before fitting. Test with `python -m pytest -q tests/test_nt_transfer_audit.py` from the benchmark folder.

Reconstruct the first paired allocation, including order within each role. Check all 48 fit directories, per-file digests, common initialization, recorded updates and each direction's aggregate against the individual fits. Replay both the earliest source minimum and the final epoch for each assay. Recalculate every Brier loss, null and AUROC from the predictions, including the validation and test gates. Keep both the macro mean and the four individual tissues. The audit checks the digests of the model states replayed by the trainer. It needs no GPU.

Preserve all 128 macro and 512 tissue readouts. For each of the 160 four-fit comparisons, report source skill matching within 0.05, eligibility on validation and test, and the complete gate. Each split contrast is hashFrag 7/25 minus family. Positive differences in Brier or absolute gap favour family filtering. The interaction subtracts the joint contrast from the single-assay contrast. Keep signed gaps and absolute gaps separate and show external Brier alongside both. These comparisons describe a single allocation with reused families.

### Quantitative checkpoint replay (#1607)

Immediately after each quantitative_grid.py fit, on the same compute node, run
`python "$B/quantitative_replay.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --targets "$COMPLETE" --cell "$CELL" --out "$REPLAY"`.
Use a fresh replay directory and the same CPU build of PyTorch and BPNet-lite. The replay reconstructs training scales and the permutation digest from the locked design, checks all three modes against the complete target panel, and reloads every retained checkpoint. It checks predictions against the stored arrays and recomputes all endpoint scores, including coverage strata and the five learning checks. The archived full-precision predictions remain the numerical reference for the loss tables.

The output has 64 rows per architecture, filter, direction and slot. The 16 single-assay and 16 joint endpoints each have selected and last rows. When both refer to the same epoch they describe one fitted state. When the source selection set has no measured profile, the selected shape row has available=0 and pass_skill=0 with blank epoch and metrics. The last epoch remains separate. Undefined losses for uncovered evaluation groups stay undefined. Require a verified replay before including a cell in a comparison and retain unavailable outputs in coverage counts.

In quantitative replay tables, `assigned_train_n` includes all sampled positions with multiplicity and `unique_train` counts distinct training indices. The endpoint field `train_n` counts all sampled positions for level and only covered positions for shape. It stays empty when no selected forecast exists. The original grid tables retain `train_n` for the assigned count. Use the same ordered assignment for both endpoints.

### Depth sensitivity of replicate shape agreement (#1609)

After verifying the complete replicate series, run `python "$B/profile_depth.py" --root "$D" --profiles "$R/profiles" --targets "$COMPLETE" --replicates "$PAIRS" --out "$NEW"`. The post hoc diagnostic retains the original 13 pairs, their joint coverage masks and their three depth strata. Each tissue with a single library remains in the QC inventory without an estimate.

For each window keep both depths and the pooled 60-bin histogram fixed. Under random reassignment of individual ends, the count allocated to the first library in a bin follows a hypergeometric distribution. Sum the exact expected Jensen–Shannon contributions across bins and average across the same covered windows as the observation. Report observed minus expected in nats, without clipping. Fragment pairing, overlapping windows and dependence among ends make this a descriptive reference. It supplies neither an inferential test nor a bound on prediction accuracy. Keep the primary shape metric and all tracks unchanged.

### Paired NT refits and common stopping (#1610)

The default slot 0 keeps the original fixed pilot including all random-encoder controls. For a first stability check after inspecting the pilot, take the first 20 paired family draws from the S68 schedule (slots 20–39, seeds 156800–156819). The follow-up measures pretrained NT-v2 only. Each slot contains both directions, both filters, both frozen and trainable backbones and the three supervision modes. Preserve the 440 updates and the multiplicity of each resampled component within its joint inclusion stratum. Repeat nt_transfer.py separately for each direction with --slot S and fresh outputs RUN/transfer_mouse and RUN/transfer_human. Run nt_transfer_audit.py --slot S on the same pair. A complete refit contains 24 fits, 64 assay and 256 tissue observations across checkpoints, and 80 paired contrasts. Keep the primary rule of separate source selection per assay, filter and supervision mode.

For every allocation, including the original pilot, run `python "$B/nt_common.py" --pilot RUN --audit RUN/audit --out RUN/common`. This descriptive check selects the earliest epoch minimizing the unweighted mean of the four source selection Brier curves (two filters by two supervision modes) for a fixed assay, direction, initialization and backbone training regime. It changes no weights. It checks the original selected and last scores and uses only the archived assay-level histories. Tissue outputs are available at the original two checkpoints only. Keep failed learning and matching checks in the denominator. The 20 refits measure sign stability under resampling and changes in the head seed. Avoid tail confidence bounds or independent-family claims from this small exploratory series.

### Quantitative comparisons by tissue (#1611)

After replaying every cell in one allocation, run

```bash
python "$B/quantitative_contrasts.py" --root "$D" --mapping "$P/paths/groups.tsv" \
  --reference "$R/heads_nt_random" --targets "$T/targets" --base "$RUN" --slot "$S" --out "$NEW"
```

Use a separate RUN for each slot, with cells/ and replays/ indexed by SOURCE_METHOD_ARCH. Keep the same targets, cohort and role order. The program checks all 64 assessment rows per cell, the training and replay digests, the ordered assignment and the denominators reconstructed from raw coverage. Use slot 0 for the pilot. Slots 20–39 reproduce the first paired resamples in S68 without the fixed-order GC-matched arm.

Read observed.tsv for each tissue, direction, endpoint, stopping rule and coverage stratum. Empty fractions refer to the whole role before stratification. The pilot has 1,280 rows at stratum all plus 1,920 depth-specific rows for shape. Every refit has 1,024 and 1,536 rows respectively. Retain the QC flags and unavailable checkpoints. In scores.tsv, available means that every required checkpoint exists. Estimable means that both external loss and the validation gap can be compared on the given stratum. Missing contrasts have no value for both. In each direct pair, positive changes in Z and |G| favor the second arm (both = 1). Compute absolute gaps within arms before subtraction. Use the same signed convention for gaps against test.

The filter comparison starts with 7/25 minus family. Sharing compares assay-specific against joint training. Composition compares GC/CpG against BPNet-lite. The interaction subtracts the joint filter contrast from the assay-specific contrast. Positive values of both interaction coordinates indicate attenuation of the filter effect under joint training. Inspect the component losses before interpreting this as robustness. Full-output learning on validation and test, learning on all five roles and source-skill matching are separate indicators. For interactions match across supervision modes within each filter. Keep all results and label matching as a conditional sensitivity analysis. No stratum-specific retraining or selection is performed.

### Sensitivity to stopping in quantitative transfer (#1613)

After the full contrasts for one allocation have been verified in RUN/contrasts, repeat the quantitative_contrasts.py command above with `--common-epoch` and a fresh output directory RUN/common. This reads the archived training histories. It first verifies their digests, independently finds each original selected epoch and checks the selected and final losses, skill diagnostics and denominators against the replays. For a fixed direction, architecture, tissue and endpoint use the earliest minimum of four equally weighted source selection curves (7/25 and family by assay-specific and joint training). A missing source shape remains unavailable. Allow level losses above one. Keep independent selection and the final epoch in the primary report.

Each allocation has 256 common-epoch observations and 320 effects before depth stratification. The corresponding totals including shape strata are 640 and 800. The common epoch can differ across architectures. Use the fixed final epoch for comparing GC/CpG and BPNet-lite at the same update count. Scores at intermediate common epochs come from the history. They add no new fits or predictions reconstructed from weights.

### Paired refit ledger (#1614)

When both series and all source-only stopping checks have completed, run

```bash
python "$B/refit_ledger.py" --root "$D" --mapping "$P/paths/groups.tsv" \
  --reference "$R/heads_nt_random" --targets "$T/targets" \
  --nt "$W/refits_nt" --quantitative "$T/refits" --out "$NEW"
```

The ledger requires every draw in slots 20–39. It reconstructs the ordered roles from the S68 reference, verifies the NT fit and history identifiers and joins the quantitative replays and their primary and common-epoch receipts. Expect 160 assignment records. Exactly 80 cover the same roles for both experiments (family or 7/25). Each draw has its own head initialization, and all draws start with the same pretrained encoder. Quantitative refits have 200 updates per fit and NT refits have 440. These records establish pairing and completeness only. They are unsuitable for comparing effects across different tasks or counting independent families.

### Cluster submission check (#1615)

When a generated Slurm wrapper uses a literal revision pin, check the exact file **before** queuing any dependent jobs. Syntax checking alone accepts missing identifiers such as `undefined`. Resolve the full commit after the worktree is ready. This preflight reads the file without executing training.

```bash
set -euo pipefail
bash -n "$wrapper"
sha=$(git -C "$checkout" rev-parse --verify "HEAD^{commit}")
pin=$(grep -F 'test "$(git rev-parse HEAD)" = ' "$wrapper")
test "$pin" = 'test "$(git rev-parse HEAD)" = '"$sha"
git -C "$checkout" diff --exit-code HEAD -- benchmarks/dna_leakage
```

Record the submitted job IDs and their prerequisites. If the guard fails, verify the state and output directories of each descendant before replacing cancelled checks. A failed postprocessing job does not invalidate completed training receipts.

### Conditional uncertainty in the fixed quantitative pilot (#1616)

After checking the pilot contrasts, run

```bash
OPENBLAS_NUM_THREADS=1 python "$B/quantitative_skill.py" --root "$D" \
  --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" \
  --targets "$T/targets" --base "$T" --out "$NEW"
```

This post hoc check uses the eight cells for family and hashFrag 7/25 from slot 0. Draw the observed number of target components with replacement in each role, with the same multiplicities across forecasts, filters and tissues. Give each covered promoter equal weight after resampling. Retain zero-end promoters for signal level. For shape, exclude empty observations only after sampling and keep the number of usable draws. Report the training-mean loss minus model loss for level. For shape, subtract model loss from the lower of the two baseline losses in each draw. Reconstruct the filter contrasts on identical queries within each draw. Report 2.5% and 97.5% pointwise percentiles across 1,999 draws with the original point estimates.

These ranges condition on the trained checkpoints, references and assays. They quantify query sampling variability only. They do not correct for multiple comparisons, estimate variability over training draws or change the original inclusion and learning checks. Keep individual selection and the last epoch separate. Intermediate common epochs lack the saved forecasts needed for this analysis.

### Signal-level calibration under reciprocal transfer (#1617)

Run `python "$B/quantitative_calibration.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --targets "$T/targets" --base "$T" --out "$NEW"` after verifying the quantitative pilot. The analysis is exploratory. It covers both primary filters and transfer directions, both architectures, both supervision modes, every tissue and the selected and final epochs. It leaves the original learning criteria unchanged.

Reconstruct the archived forecasts and keep them exactly for every original role. Apply the same frozen weights to the separate support pool from S67. Each direction has 969 target promoters, one per expanded component, separated from selection, evaluation and every eligible training pool. Recheck full input intervals and both orientations. Fit a shift or a nonnegative affine correction, with a unit penalty on deviation of the slope from one. Use the 150 source selection promoters or the first 8, 32, 64 or 128 representatives in each of 20 shared nested target permutations (seeds 156700–156719). These draws can overlap. The source arm reuses the epoch-selection examples. When target labels enter calibration, report held-out family performance as few-shot transfer. No correction uses validation, test or reserved-family labels. Leave outputs on the continuous log scale without clipping.

For each query set separate the squared mean error and variance of the error. Their differences also sum to the signed validation or test gap. Keep the unadjusted training constant, the calibration-set mean and Spearman correlation. A flat corrected predictor has undefined rank correlation. Preserve all 41,728 rows, including dependent checkpoints and all support draws. Compare raw and source-only results separately from target-assisted results. Repeated support draws address sensitivity to the available labels and do not provide independent validation cohorts.

### Sign stability of the paired refits (#1618)

Run `python "$B/refit_stability.py" --ledger "$W/paired_ledger" --nt "$W/refits_nt" --quantitative "$T/refits" --out "$W/paired_summary"` only after the cross-series check in #1614. All 160 assignments must be present. Only hashFrag 7/25 and family have paired runs for both studies. Compare those policies within each study. Binary NT and quantitative level or shape have different losses and update budgets. Never combine them into a single architecture ranking.

* `draws.tsv` has 1,136 policy comparisons per refit. It retains signed gaps, both external errors, validation and test performance, relative skill, query sizes, exposure and QC. For level and binary calls, skill uses the training constant. For shape it uses the better of the training template and the uniform profile on each evaluation subset. Selection skill keeps the original source reference. Check full-output learning even when examining depth subsets. Every training failure, missing selection and empty stratum remains visible.
* `scores.tsv` keeps 20 draws for each label and stopping rule. Positive differences in external loss and absolute gap both favour family. A tie is neither a win nor a sign flip. `both_and_test` also requires a smaller absolute test gap. Distinguish the count of finite joint estimates from the counts for individual metrics. Read signed gaps alongside the absolute changes. The primary summaries are unconditional. Learning gates include external performance and should only be used as sensitivity checks.
* `full_output_matched` compares the two trained policies within one supervision mode. `four_matched` compares single with shared supervision within each policy. Both use a tolerance of 0.05 in source selection skill. `all_matched` requires all four comparisons. Interaction and magnitude columns are repeated on the two mode rows for convenience. Count them once. For a difference D between policies they are D(single) minus D(shared) and |D(single)| minus |D(shared)|. Smaller sensitivity may reflect failure to learn.
* `stopping.tsv` follows each draw through separate source selection, final epochs and common source epochs when available. NT tissue results lack common-epoch predictions. Count sign reversals only across strict negatives and positives. The 400 rows retain all tasks, directions, tissue QC flags, training modes and depth strata. Summaries concern a fixed set of queries under joint changes in training components and initialisation. Do not treat them as independent families, population intervals or tests of a single homolog.

### Exposure and sequence composition on the same queries (#1581, #1619)

Run `python "$B/quantitative_exposure.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --targets "$T/targets" --base "$T" --out "$NEW"` on the verified first quantitative pilot. The query composition diagnostic is exploratory. The pilot has already been inspected.

On ordinary validation and test separately, mark a target promoter as exposed if a member of its expanded component enters training with hashFrag 7/25. Check that family exclusion protects all queries and neither policy exposes any external component. Use one promoter per component. Before loading the assay values, match each exposed query to at most one unexposed query without replacement. Count G or C bases and CG dinucleotides over all 300 bases. Tolerate at most six bases and one dinucleotide of difference. Maximize the number of matches, then minimize the sum of absolute GC count differences plus six times the absolute CpG count differences. Record attrition, residual imbalance and the ordered assignment digest. Preserve assignments across models, outcomes and stopping checks. For shape require both members of an existing pair to be covered. Do not rematch.

For each query take the loss under family exclusion minus that under 7/25. Let D be the mean of this benefit in the exposed members minus its mean in the matched controls. A positive D means the exposed queries benefit more from changing training policy. Report D for BPNet-lite, D for the GC/CpG predictor and their paired difference, with 1,999 common resamples of whole pairs per direction and role. Use seeds 161900, 161901, 161910 and 161911 for human source validation and test, then mouse source validation and test. In each resample omit both members of any uncovered pair. Keep the primary source-selected checkpoint and repeat at the common last epoch. External loss and signed gaps are recorded with every output. Learning criteria refer to full outputs. The pointwise ranges condition on the trained checkpoints and matches. Residual family differences, policy-wide training changes and small samples preclude attributing a difference to one relative.

### Human coordinate exposure for Caduceus-PH (#1524, #1620)

Use [the authors' public loader](https://github.com/kuleshov-group/caduceus/blob/0060a6d8079b6a040fc55d505e15972a327b70a6/src/dataloaders/datasets/hg38_dataset.py) and [training instructions](https://github.com/kuleshov-group/caduceus/blob/0060a6d8079b6a040fc55d505e15972a327b70a6/README.md#pretraining). Download [sequences_human.bed](https://storage.googleapis.com/basenji_barnyard2/sequences_human.bed) and [hg38.chrom.sizes](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes) into a fresh INPUT directory. Run `python "$B/cad_exposure.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --bed "$INPUT/sequences_human.bed" --sizes "$INPUT/hg38.chrom.sizes" --out "$NEW"`.

The loader selects a split and replaces each end by start plus 1,048,576. At 131,072 bases per sequence it indexes eight adjacent inputs per BED row. At chromosome ends each input shifts back to remain in bounds. Count an overlap with any training input and complete containment in a single input separately for every 300-base human window on the first expanded assignment. Count simultaneous contact with validation or test and check the same roles against the literal BED intervals. Do not merge windows before testing containment. The five training policies share downstream evaluation queries.

This is a coordinate audit of one public implementation and the pinned checkpoint identity. The actual batches, masking, precise training FASTA content and past training code are unverified. These counts establish neither label leakage nor a clean pretraining holdout. Human intervals do not resolve homologous exposure in mouse. For [NT-v2-50m](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-50m-multi-species), audit the [separate multi-species collection](https://huggingface.co/datasets/InstaDeepAI/multi_species_genomes).

### NT-v2 reference matches and public split assignment (#1524, #1621)

Run `python "$B/nt_corpus.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference-dir "$R/heads_nt_random" --encoder "$D/nt_pre" --metadata "$INPUT" --hg38 hg38.2bit --mm10 mm10.2bit --mm39 mm39.2bit --out "$NEW"` after verifying the frozen checkpoint receipt. No model training or target assay values are needed. Supply these pinned metadata to INPUT.

* From [the July 2023 release-time snapshot](https://huggingface.co/datasets/InstaDeepAI/multi_species_genomes/tree/2f4b74ca1e83e18c8c6e18f208c709b746c98b1d) save urls.txt and multi_species_genomes.py with the prefix `release_`. Retrieve both files and original_urls.csv without the prefix from the [updated snapshot](https://huggingface.co/datasets/InstaDeepAI/multi_species_genomes/tree/b7326579fa3528b5896f5f4aa1554ad69ad5f105). These files are checked as data. The generator is never executed. Reconstruct the two literal tail slices in order. original_urls.csv is a provenance list only.
* Use the primary chromosome reports under [NCBI assemblies](https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/) for 405/GCF_000001405.40_GRCh38.p14, 635/GCF_000001635.26_GRCm38.p6 and 635/GCF_000001635.27_GRCm39. Keep the assembly_report.txt filenames including their prefixes. For each of hg38, mm10 and mm39 obtain BUILD/bigZips/BUILD.chromAlias.txt and BUILD/bigZips/BUILD.2bit from [UCSC](https://hgdownload.soe.ucsc.edu/goldenPath/) and save the alias table as BUILD.alias. Include the [mm10 to mm39 chain](https://hgdownload.soe.ucsc.edu/goldenPath/mm10/liftOver/mm10ToMm39.over.chain.gz). Checksums are in nt_corpus.py.
* Compare the full input on the original strand against its benchmark build. Require versioned accessions and matching chromosome lengths. For mouse accept one ungapped placement of the entire 300 bases, reorient and compare bases again. Record unmapped, multiple, non-primary and changed windows separately. Distinct indices can occur in multiple policies. Keep every policy denominator. Exact means agreement at the projected locus on the public reference. It does not assert global uniqueness.
* Assess containment of exact matches within a single released generator chunk of 6,200 or 12,200 bases, before sampling offsets. Follow the generator's fixed stride and discarded tail. These are hypothetical counts for sequences available in the collection, including its validation split. Do not equate any of these counts with observed pretraining membership. The actual optimizer inputs of the checkpoint remain unknown.

### Trainable Caduceus-PH checks before downstream comparisons (#1524, #1622)

Keep the paired directions tied at the input and output projections, including during updates. Use the same initialization path as caduceus_cpu.py. Compare all 16 bidirectional layers with the Transformers 4.48.3 slow implementation at both starts. Check every gradient tensor with a common projection on the first 23 positions of each orientation. Require relative gradient error at most 0.002 over all parameters and elementwise tolerance 0.005 relative plus 0.00005 absolute. Use a forward tolerance of 0.0005 relative plus 0.0005 absolute. Disable TF32 and activate deterministic PyTorch algorithms. Activation checkpointing recomputes deterministic blocks without dropout.

Run `python "$B/cad_trainable.py" --root "$D" --out "$NEW" --cpu` for the CPU recurrence check and omit `--cpu` on a scheduled GPU for the fused scan. Run the latter with CUBLAS_WORKSPACE_CONFIG=:4096:8, PyTorch 2.9.1+cu126, Python 3.13 and the verified Linux x86_64 [Mamba 2.3.2.post1 wheel](https://github.com/state-spaces/mamba/releases/tag/v2.3.2.post1) for cu12torch2.9cxx11abiTRUE-cp313. Install into an isolated folder without replacing other environments. Verify the wheel and extension hashes in cad_trainable.py. Use a GPU supporting the supplied kernels, excluding the GTX 1080 nodes. The CPU path uses no extension.

Both checks replay the two-strand mean on full 300-base source-selection inputs against saved frozen representations, two on CPU and 25 on GPU. The GPU check repeats the short backward pass, swaps the two orientations and times evaluation and gradient updates with a synthetic objective at a batch of 25 original windows. These checks use no assay labels. The resulting states must be discarded. A successful numerical check does not demonstrate learning or robustness.

For #1624 add `--initial "$W/ph1622/initial/random.safetensors"` to the GPU command and to CPU checks that compare different nodes. The CPU reference used seed 1559 on griffin. The same seed on laplas produced small numerical differences. The archive was generated by calling `model(root,True,None)` on griffin with the reference environment, one PyTorch thread and deterministic algorithms enabled. Compare checksum(net) to RANDOM_STATE before exporting cloned contiguous state_dict values with safetensors.torch.save_file. Restore this same archive for every downstream random start. Verify its digest before loading and the digest of the restored model including tied weights afterwards. Keep the pretrained checkpoint separate.

### Matched PH and NT transfer pilot (#1524, #1623)

Require both fixed-state numerical checks under CHECKS/cpu_fixed and CHECKS/gpu_fixed before training. Run on the same GPU model and software as the verified GPU check. Use a fresh pilot directory and record all results across both starts on slot zero. Reuse the NT training loop with two full orientations, identical role indices, supervision masks, minibatches, initial head weights, 20 epochs and 440 updates. The 256 PH features are centered per input, multiplied by the square root of two and zero-padded to 512 before the same non-affine LayerNorm and readout. This preserves mean square over the 512 inputs and nominal head shape. Only 256 input dimensions carry PH information. Backbone parameter counts, tokens and compute still differ.

Run `python "$B/cad_transfer.py" --root "$D" --mapping "$P/paths/groups.tsv" --baseline "$R" --checks "$W/ph1622" --pilot "$PILOT" --source "$SOURCE"` for mouse and human. Each source produces 24 fits. Inspect runtime and memory from the GPU check before requesting resources. Keep each source on the same revision and GPU model through any resume. Use the same command with `--nt-audit "$W/audit"` in place of the source option after both complete. Check every allocation against the NT pilot, all 640 macro and tissue scores, 48 resource records, all histories and the shared head initialization. Run nt_common.py with this pilot and its own audit for the assay-level common stopping sensitivity. Report the last epoch for equal-budget comparisons and keep individual source selection separate. Do not rank sensitivity for inadequately learned outputs.

### Intergenic feasibility before opening outcomes (#1625)

Download [hg38 to mm10](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/hg38ToMm10.over.chain.gz) and [mm10 to hg38](https://hgdownload.soe.ucsc.edu/goldenPath/mm10/liftOver/mm10ToHg38.over.chain.gz) from UCSC. Run `python "$B/synteny_capacity.py" --chains "$CHAINS" --annotations "$R06/input" --out "$NEW"` using the pinned RefSeq tables. No peaks or signal tracks enter this step.

Select the central 300 bases of each gap-free forward block long enough to contain them, rounding the left coordinate down. Require a single full placement in each direction and exact return of the original interval and orientation. Count competing full placements before chromosome filtering on the destination. Restrict both sides to autosomes, excluding human chromosome 22. In both species, require the full interval to lie at least 5,000 bases from every annotated transcript body. For the 2,114-base context sensitivity extend each side by 907 bases and recheck the full interval. This does not imply alignment of the flanks.

Count spatial components by merging overlapping windows on either side. As a separate diagnostic, link all windows sharing a parent chain in either direction and take the transitive closure. Neither count measures independent biological families. Preserve both coarse and fine spatial scales. Before use, check historical coverage, sequence similarity, repeats, pretraining exposure, assay independence, learning and power. The proposed endpoint is transfer across aligned intergenic regions. It cannot confirm the earlier promoter-family hypothesis.

### Historical contacts in the intergenic panel (#1626)

Run `python "$B/intergenic_history.py" extract --root evidence --candidates "$NEW/candidates.tsv" --archive "$A"`. Under evidence, keep v04/ucsc/hg38.2bit and v06/input/mm10.2bit and the four score tables named in SOURCES. Use `python "$B/intergenic_history.py" audit --archive "$A" --out "$OUT"` on one CPU with 12 GB. The decompressed digest is pinned. Each pair ID is its zero-based data-row index in the pinned candidate file. The archive excludes outcomes.

For each width separately, keep both species together and link overlapping intervals in either species or a shared exact canonical 41-mer across pairs, including masked sequence. Ignore words spanning unknown bases and quarantine the whole connected component for any non-ACGT base, physical historical overlap or shared historical word. The coarse sensitivity additionally joins parent chains before propagation. Use one role per retained component. Report per-source and union counts since contacts can overlap. Masked bases are a diagnostic across both members, not an exclusion. For v04 count GRCm39 by sequence only, GRCh38 by sequence and coordinates. For v05 use the 200-base mapped K562 windows. For v06 and v08 conservatively extend all 300-base tissue candidates by 1,035 on both sides to cover 2,114 bases and shifts of 128, including never-trained candidates.

No shifts in the new panel. Recompute the graph over the full union before adding shifts or comparing different widths on common splits. A clean row against these four inventories does not establish lack of more distant homology, pretraining exposure or overlap with other historical screens.

### Native FOLD_1 capacity for paired intergenic windows (#1627)

Use the archive from #1626, the reciprocal table from #1625 and the pinned fold files from fold_exposure.py. Run `python "$B/intergenic_folds.py" --candidates "$NEW/candidates.tsv" --archive "$A" --regions "$BED_DIR" --hg38 hg38.2bit --mm10 mm10.2bit --out "$OUT"`. Require full coverage of each central 300 bases within the corresponding scored interval. Enforce assembly bounds, a 1,024-base shift allowance for training inputs and exclusion of retained validation inputs. Check the real historical interval widths in #1626 and separately expand each old centre to the full 1,048,576 bases. GRCm39 has no direct mm10 interval.

Restrict to pairs with eligible anchors in both species before packing. Report the smaller of the two one-species packing sizes and the paired query count as an upper bound on the number of disjoint paired inputs. The packings need not match across species. No sequence or assay filter is implied. This scenario uses long inputs around native fold anchors and is separate from centered 300 or 2,114-base windows.

### Intergenic transfer to the earlier liver assemblies (#1628)

Run `python "$B/intergenic_liver.py" --archive "$A" --history "$OUT" --meta "$R09" --files "$R10/liver_peaks" --out "$MAPPED"`, using the inputs and quarantine file in #1626. Require the exact full sequence after a unique reciprocal lift to hg19 and mm9 with the earlier liver_lift guard against competing partial hits. Read chromosome names only from the pinned 17 library files. Chromosome presence does not establish local signal or coverage. Join physical overlaps in either older assembly to the original graph and propagate mapping failures across whole groups. Keep the two widths and graph definitions separate. Use the same retained joint groups at the widest input for any later comparison and rerun checks before adding shifts.

The two series have already contributed promoter measurements. Reusing these assays with different loci does not provide independent donors. This stage uses no per-window labels or performance scores.

### Historical word diagnostics before opening responses (#1629)

Run `python "$B/intergenic_repeats.py" --archive "$A" --history "$OUT" --liver "$MAPPED" --out "$DIAGNOSTICS"` on one CPU with 12 GB. Use the same 6,865 pairs eligible for both widths before quarantine. Replay all 300 and 2,114 base exact contacts per pair. Classify each 41-base word as wholly central, crossing the boundary or wholly flanking. Counts are by pair and a pair may occur in multiple classes. Flag an 81-base extension only on a full contiguous match, centered at the same word. The region designation refers to the 41-base core. Count frequency by historical row containing the word on either strand. Multiple positions in a row count once. Distinct rows can represent overlapping loci. A single record plus a clear extension indicates a more localized exact match in this inventory, without proving homology.

Report a low-complexity proxy of at most eight distinct contiguous trinucleotides in a 41-base word independently of the 2bit mask. Require no lowercase positions for an unmasked hit. The v04/windows inventory lacks validated mask information, so it cannot establish a clear historical match on its own. Count each pair with any qualifying hit once per category. A masked-only query pair has no fully unmasked matching word in either member. A simple-only pair has no matching word above the diversity threshold.

The primary filter still excludes every exact match. For two diagnostic sensitivities vary the historical word condition only (unmasked query, or known unmasked on both sides), keeping overlaps, ambiguous bases and the original full graph fixed. These sensitivities do not qualify additional windows for training. Compare GC per base, CpG per adjacent position and masked fraction on each side, separately for both widths. These are selection diagnostics without phenotype labels.

### Connecting alignment chains through discarded windows (#1632)

Run `python "$B/intergenic_bridges.py" --candidates "$NEW/candidates.tsv" --history "$OUT" --liver "$MAPPED" --out "$BRIDGES"`. Read the pinned files from #1625, #1626 and #1628. At each width keep the measured cohort fixed to the locally eligible liver pairs for the first five rows. Only the graph used to link those observations varies. Build parent links over all candidates, add physical overlaps in either species, then include exact word links from the full historical graph. Verify the resulting partition against #1626 in both directions. Contrast this with building parent links over locally retained components after historical exclusion and after assembly checks. The final strict row changes the denominator to the strict #1628 cohort.

The smaller side of a two-way whole-group split cannot exceed the number of observations outside a largest component or half the cohort. Compute the exact maximum by subset sums. This is a feasibility calculation, without balance, learning, extra roles, new assay quality checks or ZSV guarantees. Rebuilding links after exclusions is a sensitivity analysis. It cannot certify independence from previous cohorts.

### Sensitivity to known intergenic alignments before label access (#1633)

Use the strict 300-base liver component set from #1628. Run `python "$B/intergenic_hashfrag.py" --archive "$A" --candidates "$NEW/candidates.tsv" --liver "$MAPPED" --out "$COVERAGE"` with hashFrag 1.0.2 and two CPUs. Sort decimal coarse_joint IDs by SHA256 of the ASCII string DNA-1633/v1/ followed by the decimal ID. Reserve the first 65 of 322 groups (703 pairs). The remaining 257 groups contain 2,901 pairs. Both members always inherit the same reservation. Check overlaps in hg38, mm10, hg19 and mm9, parent-chain contacts and canonical 41-mers across this boundary. Do not feed reserve inputs into either search or grouping.

Search all visible records on both strands at word size 7 with the standard target limit 500, then repeat against the same database contents allowing all 11,604 strand-specific records. Use the upstream corrected score and groups for thresholds 25 and 60. Independently replay links, merging strand IDs. Count direct known-pair hits in either direction and connectivity including indirect links. Report full-group size to expose trivial high coverage from merging unrelated inputs. Compare original alignment orientation, presence of any masked base and fraction identical across exactly 300 aligned positions (<70%, 70 to <80%, ≥80%). The presence of a known alignment is a reference for coverage, not a functional label. This screen assigns no training roles and does not estimate model leakage. Treat the 65 reserve groups as an upper limit on independent units, subject to further checks.

### Between-draw query variation in S68 (#1636)

Run `python "$B/role_resampling.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --ledger "$W/paired_ledger" --out "$OUT"`. This corrects the old fixed-query description in the first stability manifest and local draft 0.16. Preserve the earlier files as historical records. The generator samples whole components within joint membership strata across all roles and both directions, including evaluation roles. Within a draw, hold the ordered evaluation indices and multiplicities constant across policies. Across draws, query support and multiplicity can change along with training, stopping data and initialisation.

Compare the replay against all 160 ordered assignment digests. Audit the unresampled reference role at each original order, including omitted components and shared components across species. The inverse concentration statistic is the squared total weight divided by the sum of squared component weights. It describes repeated observations within a draw. It is not a count of independent replications.

### S68 learning checks at each stop and across stops (#1635)

Run on the unmodified S90–95 ledger, summary and both sets of refits.

```bash
python "$B/learning_attrition.py" --ledger "$W/paired_ledger" --summary "$W/paired_summary" \
  --nt "$W/refits_nt" --quantitative "$T/refits" --out "$W/gate1635"
```

The audit reconstructs each output from measured losses and controls. Follow the cumulative columns vt, source_ok, full and matched. The mutually exclusive fail_* counts give the first failure in this descriptive order, including a separate external check. Raw role flags can overlap. Compare filters within each mode and modes within each filter separately. The all row intersects checks across applicable rules within a draw (two rules for binary tissues, three otherwise). Depth strata share the full-output gates and add no comparisons. No subset defines the primary endpoint.

### Separate training composition and initialisation at fixed queries (#1640)

This exploratory control reuses the quantitative slot-zero inputs and assay outcomes. Freeze source selection, ordinary validation, test and external roles, including order. Pin every training component touching those queries in either direction at multiplicity one. Bootstrap other components in joint training membership strata. Retain the original draw 0 and ten conditional resamples. Cross both initial states (15520 and 164001) with all draws, filters (7/25 and family), directions and assay modes. Use BPNet-lite, 300 bases, 20 epochs, batch size 55 and exactly the same minibatch positions throughout (seed 15520). The model seed is separate from the permutation seed. This estimates variation conditional on the original exposure pattern and ordered queries.

```bash
args=(--root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random")
python "$B/fixed_queries.py" "${args[@]}" --out "$W/fixed1640"
for draw in {0..10}; do
  python "$B/fixed_queries.py" "${args[@]}" --preflight "$W/fixed1640" --targets "$T/targets" \
    --draw "$draw" --out "$W/fixed1640_$draw"
done
```

Compare changes at fixed starting weights across draws, then between starts within a draw. Report every condition. Keep the two primary directions, original 0.05 source tolerance, output-specific learning criteria, separate and shared source minima and last epoch. Compare filtering and supervision separately. Do not select by evaluation loss or reuse these donors as independent replication.

### Whole-group capacity on the 300-base liver panel (#1643)

```bash
python "$B/intergenic_joint.py" --folder "$W/hf1633" --out "$W/joint1643"
```

Check the two immutable tables before evaluating both target limits. Starting with visible chain groups, add native hashFrag membership on either assembly alone and then on both together. The native IDs refer to one joint search. The largest component and best smaller side describe a whole-panel isolation constraint. They do not measure predictive leakage or the capacity of an analysis that discards inputs.

### Fixed intergenic allocation diagnostic (#1639)

Read [the feasibility protocol](INTERGENIC_PROTOCOL.md) before considering the assay data. This allocation is a screen using only group membership. It is ineligible for training.

```bash
python "$B/intergenic_roles.py" --folder "$W/hf1633" --out "$W/roles1639"
```

The allocation table records a candidate role and four zero-based training orders. A value of -1 indicates exclusion. Count contacts between evaluation roles separately from the training exposure being tested.

In the allocation table, chain identifies the original group. Only the order_* fields encode membership and position in a training arm (#1645).

### BPNet-lite numerical replay audit (#1641)

```bash
python "$B/fixed_cpu_audit.py" --preflight "$W/fixed1640" --cells "$T/cells" \
  --repeat "$W/fixed1640_0" --out "$W/cpu1641"
```

This checks all 24 fit file receipts and compares the 12 original starts against the corresponding archived pilot. Require a completed manifest even if the subsequent byte comparison exited nonzero. Run a second time with kraken1641_0 as repeat and a new output directory for the original-node replay. Separate changes at identical epochs from changes in the selected epoch. The 256 rows are paired measurements, including final and source-selected stops. They are not independent replications.

### Same-node stopping control (#1647)

Repeat the one CTCF fit whose source minimum changed in the cross-node diagnostic. Run on the orthrus-1 node in the original environment with one CPU thread. Check the original training files against 2c60f8f before launch.

```bash
python "$B/fixed_stop.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" \
  --targets "$T/targets" --cells "$T/cells" --repeat "$W/fixed1640_0" --out "$W/stop1647"
```

Record source minima and margins for every output of this fit. Report byte comparisons separately for trajectories, predictions and model archives. The diagnostic uses an inspected case and is outside the primary series.

### Replay and audit each fixed draw (#1648)

Run on the original training node with a single CPU thread. This is inference from saved states. For each completed draw i from zero through ten use a fresh destination.

```bash
python "$B/fixed_draw_audit.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" \
  --targets "$T/targets" --preflight "$W/fixed1640" --folder "$W/kraken1641_$i" --draw "$i" --out "$W/draw1648_$i"
```

All 24 fits are required. The 768 observations cover complete outputs at the individual source minimum, the common source minimum and the last epoch. Only the two saved stages admit direct weight replay. Check the common epoch against the trajectory. The 960 comparison rows include one interaction per quartet. A positive attenuation term is a smaller absolute filter effect with joint supervision. The both flag for a policy gain is meaningful on filter rows only. Inspect original predictions, loss and signed gaps before interpreting any reduction. Keep diagnostics from other nodes in separate folders.

### Candidate rat and macaque liver cohort (#1649)

Read [the cohort and interval rules](RODENT_PRIMATE.md) first. Use the original family metadata, without assay tracks.

```bash
python "$B/rodent_primate_metadata.py" --soft "$W/sources1646/GSE159815_family.soft.gz" --out "$W/meta1649"
```

The seven records include exclusions. The four candidates still require sample and locus verification. A separate accession alone is insufficient to infer an independent donor or family.

### Reciprocal rat and macaque intergenic intervals (#1646)

Follow RODENT_PRIMATE.md. Use the two reciprocal over.chain.gz files and ncbiRefSeq.txt.gz for each assembly renamed to rn6.refseq.gz and rheMac8.refseq.gz in the input directory. Both chain checksums come from the corresponding UCSC liftOver/md5sum.txt. Run without measurements.

```bash
python "$B/rodent_primate_intervals.py" --sources "$W/sources1646" --out "$W/intervals1646"
```

Pair indices start at zero. The first screen reports coordinate and parent-chain packing only. Masks, identity, exact-word history and projection to prior genomes must still be checked.

### Source experiment and sequencing depth audit (#1650)

Reconcile the [ENA run inventory](https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJNA670507&result=read_run&fields=run_accession,experiment_accession,sample_accession,secondary_sample_accession,scientific_name,library_layout,instrument_model,read_count,base_count,fastq_md5&format=tsv) as runinfo.tsv with the [SRA RunInfo snapshot](https://trace.ncbi.nlm.nih.gov/Traces/sra-db-be/runinfo?acc=SRX9397447,SRX9397459,SRX9339411,SRX9339412) as ncbi.csv. Keep the pinned snapshots if the upstream order changes.

```bash
python "$B/rodent_primate_runs.py" --metadata "$W/meta1649" --sources "$W/sources1646" --out "$W/runs1650"
```

The raw number of paired spots is not the number of usable fragments or measurements. The macaque samples differ in mean bases per pair, age and sex. Treat run depth as a confounder, retain donor-specific results and avoid a confirmatory comparison of peak frequencies without an independent measurement control.

### Whole-window identity and historical contacts (#1651)

```bash
python "$B/rodent_primate_sequence.py" --sources "$W/sources1646" --intervals "$W/intervals1646" \
  --archive "$W/intergenic.tsv.gz" --out "$W/sequence1651"
```

Use rn6.2bit and rheMac8.2bit from UCSC bigZips. The historical scan reads all previous records including the earlier intergenic panel with available flanks. Each non-ACGT window and historical 41-base contact quarantines its entire component. Mixed counts trace groups represented in multiple bands. The remaining set still needs a coordinate projection audit. No outcome data enter this step.

### Prior-assembly coordinate audit (#1652)

Use the five UCSC liftOver files listed in rodent_primate_projection.py, without reading any response tracks.

```bash
python "$B/rodent_primate_projection.py" --sources "$W/sources1646" --intervals "$W/intervals1646" \
  --archive "$W/intergenic.tsv.gz" --out "$W/projection1652"
```

All aligned fragments, down to one base, enter the historical contact check and connect projected overlaps. For each of hg38, mm10 and mm39 require a unique full placement of at least one member of the reciprocal pair within one block, with every other projected fragment supporting that same placement after orientation. Alternative parents on a side make placement uncertain. For mm39 only the rat has a direct chain in this inventory. The reciprocal rat interval supplies the paired coordinates. A full rat placement does not rule out additional macaque paralogs. This conservative screen may exclude divergent loci disproportionately. Keep the counts by reason and do not infer independence from missing coverage.

After taking the union of coordinate and sequence groups, propagate all exclusions again across the final groups. A 20% reserve and at least 20 calibration groups at 10% of visible groups require at least 239 initial groups with ceiling rounding. Fewer groups disqualify this design. More groups do not guarantee sufficient power. Do not rank or inspect any outcomes during this audit.

### Combined historical isolation and size bounds (#1653)

```bash
python "$B/rodent_primate_union.py" --intervals "$W/intervals1646" --sequence "$W/sequence1651" \
  --projection "$W/projection1652" --out "$W/union1653"
```

Check pair order and receipts, reproduce upstream tables, then link both sets of components over the full inventory. The stage called both is a diagnostic intersection of row flags. The additional stage counts losses when exclusions cross the two graphs. Only eligible groups survive. All four stages use final component IDs. Bands can share groups and exclusion reasons can overlap.

For every nonempty subset of the five visible roles, add the numbers of groups it would receive. Even assigning it the largest groups cannot yield more than their combined size. Compare this upper bound with the sum of the corresponding role minima. The training minimum applies to the arm excluding entire query groups. Bounds are necessary only. No roles are assigned, and the counts do not measure exposure, independence or power.

### High external performance with ordinary exposure (#1654, #1529)

```bash
OPENBLAS_NUM_THREADS=1 python "$B/external_controls.py" --out "$W/controls1654"
```

Twenty independent panels use 64 uniformly random symbols per example, with 10% independent edits resampled for any unchanged child. Each fit uses 768 examples. Toggle access to all relatives of the 128 validation and 128 test queries, replacing them one for one. Separately replace 128 unrelated training examples with parents or exact copies of half the 256 fixed external queries. The last 256 training examples stay fixed. Only external=clean is valid for transfer. The other arms test whether the same score could arise under contamination. Never pool them with valid observations.

For each of four synthetic tasks, compare a deterministic rule, an independent family code and a mixture. The site rule flags symbol zero. The sequence rule reverses position and symbol order. The binary proxy thresholds the GC count at 32. The scalar rule uses standardized GC count. In mixtures, substitute another class at 12.5% of family-specific outputs or add a shared normal offset with SD 0.5. No target is an experimental measurement.

Fit empirical probabilities conditional on the local symbol or binary GC feature, or least squares for the scalar. A second predictor retrieves a training residual when at least 48 of 64 positions match the nearest example. For categorical outputs use the neighbour label only where local features agree. The threshold is fixed across all panels. Score MSE, binary Brier or summed multiclass Brier, and compare with the training mean at each output. Passing both ordinary roles is a descriptive gate that can itself be fooled by family access. Report the two roles separately. Resample complete paired panels, never output positions.

### Is apparent learning just a more precise estimate of the mean? (#1655)

```bash
python "$B/external_nulls.py" --source "$W/controls1654" --out "$W/nulls1655"
```

This post hoc check only examines the pure family signal with a clean external set. Reproduce the original decision using the positional mean, then compare the same predictions to an unconditional training mean pooled over positions and to the exact marginal of the random generator. Positive gain means lower error than the reference. Compare the two ordinary arms separately. The known marginal is available only in the simulation. Do not pool across tissues, strands or positions with different base rates without justification.

For #1657, rerun the #1652 command with a fresh output directory. The binary archive carries 71,660 human intervals, 22,881 mm10 intervals and 1,025 mm39 intervals. Validate these counts and both decoded keys before comparing projected locations. Earlier consumers of the binary reader keep their original types.

### Does correspondence with the target improve saved predictions? (#1659)

```bash
python -u "$B/forecast_pairing.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --targets "$T/targets" --ledger "$W/paired_ledger" --nt "$W/refits_nt" --quantitative "$T/refits" --slot 20 --out "$W/pairing1659_20"
```

Evaluate each previously scored slot from 20 through 39 in a fresh directory, or omit --slot for one complete pass. Use only saved individual source minima and last epochs. There are no per-tissue forecasts at common epochs in this archive. Report each tissue and stage separately. Keep repeated group multiplicities and the historical validation/test gate. The hf_exposed and hf_unexposed subsets refer to training relatives under hashFrag 7/25 in both arms. Actual kin is zero in the family arm. Do not select or refit on these subsets or on external results.

The reference is the original training mean. Compare with the held-out mean of predictions, then with the expected error after uniformly reassigning the same predictions to the same observations. Include self-pairs. The difference between this expectation and observed loss isolates pairing. The expected loss increase relative to the constant predictor measures the cost of dispersion. For squared errors these equal twice the population covariance and the prediction variance. For profiles use Jensen-Shannon divergence in nats over covered queries and evaluate the full Cartesian expectation by grouping equal target values within bins. The uniform profile remains an additional gate. This descriptive identity requires no exchangeability assumption and provides no permutation test. Treat repeated forecasts on overlapping draws as dependent.

### Why was the liver comparison stopped? (#1665)

```bash
python "$B/rodent_primate_attrition.py" --intervals "$W/intervals1646" --projection "$W/projection1657" --out "$W/attrition1665"
```

A direct contact and an uncertain placement may occur on different members of one group. Each row partitions groups and pairs into four exclusive categories. The assembly union counts any prior contact only once. To compute the optimistic bound from contact alone, add uncertain-only and clear counts. The individual and parent stages are descriptive upper bounds. The projected union leaves 11 groups before sequence checks, below the required 239. Do not rank, reserve or train on this cohort.

### Draw support and four-model comparisons (#1668)

Run `python benchmarks/dna_leakage/draw_support.py PATH_TO_EXTRACTED_V020 NEW_OUTPUT_DIRECTORY` locally. The script checks three aggregate inputs against their exact archive digests. It needs no tracks or model weights. Positive filter contrasts mean lower loss or smaller gap under family exclusion than hashFrag 7/25. Inspect both signed gaps, both ordinary changes and the absolute gaps together. Reuse the S107 diagnostic without using any external threshold to choose comparisons.

The three exports contain 7,680 filter comparisons, 3,840 matched-design quartets before exclusions and 144 summaries. Read quartet counts only from pooled rows. For each draw, tissue, endpoint, direction and stopping rule, both modes must meet the input and filter checks. Check the source score tolerance of 0.05 again between modes under each filter. Less sensitivity requires smaller absolute filter effects for external loss and both absolute gaps. Also report whether both external losses were preserved or improved.

Resample 20 complete draws 10,000 times with one common set of multinomial counts (NumPy seed 1668). Recompute the fraction of jointly improved comparisons among eligible comparisons. Count replicates without eligible rows separately. Report deletion ranges for draws and tissues. This estimates Monte Carlo sensitivity conditional on the original family pool. These draws already resample families, roles and initialization. They cannot establish biological replication or a population confidence interval.

### Binary error components (#1669)

After #1668 run `python benchmarks/dna_leakage/brier_components.py PATH_TO_EXTRACTED_V020 NEW_OUTPUT_DIRECTORY`. This joins S107 losses to the previous ranking scores for 2,560 comparisons. The target variance cancels between filters for the same queries. Bias is the reduction in squared mean error. Net is the gain from the change in twice the covariance minus prediction variance. Their sum recovers the Brier gain. Take the external component minus the ordinary component for the signed gap. Do not apply a linear decomposition to an absolute gap crossing zero. Positive AUC change favours family exclusion. No recalibration or additional model selection occurs.

### Liver ATAC in cattle and pig (#1671)

See [the cohort audit and metadata reproduction steps](LIVESTOCK.md). Keep related animals together and address the unresolved dates before considering biological measurements.

For #1672 use [the coordinate screen](LIVESTOCK.md#genome-level-capacity-before-tracks) to assess feasibility before any donor selection or label access.

For #1675 use [the cross-study lookup](LIVESTOCK.md#cross-study-donor-exclusion) before counting liver ATAC donors in PRJEB14330 and PRJNA665194.

For #1674 run [the six-chain projection audit](LIVESTOCK.md#coordinate-contact-with-pre-existing-panels) before any choice of liver ATAC tracks. The 404 groups are a preliminary coordinate upper bound.

### Class composition in fixed NT-v2 predictions (#1676)

Run `python "$B/nt_class_gap.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --ledger "$W/paired_ledger" --nt "$W/refits_nt" --out "$W/class1676"`. Use the 20 archived draws without changing probabilities, epochs or assignment. Verify labels against saved class counts and recompute Brier, AUROC, kin counts and assignment indices for each tissue, mode and stopping rule.

Use the average of positive and negative class losses as a diagnostic under equal weights. Split each signed gap exactly into the change from class proportions at average conditional losses and the change from conditional losses at average proportions. These mixtures describe fixed outcomes. Never use them for fitting, checkpoint choice or replacing the original learning criteria. A missing class makes this diagnostic unidentified. Counts of groups in the two classes can overlap.

For #1677 see [pig liver specimen links and protocol conflicts](LIVESTOCK.md#related-male-pig-samples-and-a-protocol-discrepancy). Exclude this paired intervention from the independent donor comparison.

### Original evaluation groups and resampled prevalence (#1679)

Run `python "$B/role_composition.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --scores "$W/class1676" --out "$W/composition1679"`. Each original query appears once per direction and role. Reconstruct the 20 draws by their integer weights, including zeros. Verify sample sizes, distinct groups and positive counts against the archived scores before interpreting any difference.

The original ordinary panel required curated pairs, one MGI member per species and an orthology link. The external panel used previously unrepresented families and allowed a missing opposite-species record. Missing historical flags are unknown. Panel membership cannot establish genome-wide copy number. For future comparisons freeze a shared candidate rule, prior-contact exclusions, input quality requirements and sequence-composition bins for both ordinary and external roles before inspecting activity. Record the unmatched fraction and retain an unadjusted analysis. Keep a separate estimand for transfer to unpaired genes.

### Original history and actual training exposure (#1680)

Run `python "$B/role_history.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --ledger "$W/paired_ledger" --composition "$W/composition1679" --out "$W/history1680"`. Reconstruct the pre-sampling graph from all accepted pairs and check every archived history flag. Source columns are overlapping reasons at the component level. Direct hits include prior representation of the query family. Paired hits include a contact through the other species. Exposure instead counts an expanded-group match to an actual training record in the same draw. Count both query occurrences and distinct exposed draws. Do not equate this with memorization or pretraining exposure.

### Shared evaluation support for fixed NT forecasts (#1681)

Run `python "$B/nt_shared_support.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --ledger "$W/paired_ledger" --nt "$W/refits_nt" --composition "$W/composition1679" --scores "$W/class1676" --out "$W/shared1681"`. Use the 20 archived draws. In each direction and draw, stratify by whether an MGI partner is present in the panel, GC count in bins of 15, and CpG count in bins of five. Bins start at zero. Give each stratum the minimum of its three multiplicities across validation, test and ZSV. Spread this weight evenly among its occurrences in each role, including repeated queries. Sum weights per expanded group before computing the inverse sum of squared normalized weights.

Both signed and absolute gaps use a single weighted external estimate per readout. Retain the original stopping rules and eligibility. Input matching does not resolve donor, historical or pretraining differences. Weighted estimates on old panels remain exploratory.

### Rotating an internal holdout in the same sampling frame (#1682)

Run `python "$B/role_rotation.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --history "$W/history1680" --out "$W/rotation1682"`. Use the 843 original paired validation and test groups with previous study history. They form one common retrospective population. No external, support or reserve queries enter the rotation. Match the first remaining group in a fixed random order to its two nearest remaining neighbours using the sum over species of absolute GC count differences plus three times absolute CpG count differences. Resolve ties by the same order. A second random stream assigns the three roles within each triple. Across three cyclic rotations each pair serves once per role, identically in both directions.

Within each rotation remove all groups of the 281 internal holdouts and 150 source stopping records from the original unfiltered source pool before running any filter. Keep ordinary roles fixed across methods, with 281 queries each and 550 training records per method. Do not reuse any earlier hashFrag assignments, fitted parameters or checkpoint choices. Input composition and the common history flag do not establish equal assay difficulty. This is a crossover diagnostic on previously seen data. Do not pool it with independent replication.

### Visible search and matched training lists (#1683)

Run `python "$B/rotation_filters.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --history "$W/history1680" --rotation "$W/rotation1682" --out "$W/filters1683"`. Verify all ordered roles against the rotation before launching hashFrag 1.0.2. Search only the source pool and ordinary queries, at word size seven with a limit of twice the visible input count. Replay components at thresholds 25 and 60 and check native groups on both orientations. Save group membership, training indices and priority order for audit. Always define the reported kin fraction by the same expanded graph.

### MLP crossover diagnostic (#1684)

Run `python "$B/rotation_mlp.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --history "$W/history1680" --rotation "$W/rotation1682" --filters "$W/filters1683" --out "$W/mlp1684"` with one CPU thread. Validate the six search spaces, saturation, train membership, priority, expanded groups and frozen feature digest before fitting. Train the existing 261-feature MLP for 50 full-batch updates from each of seeds 15520 and 164001. Keep source-selected and final checkpoints. The two single-assay models each supervise four tissues and the shared model supervises eight outputs.

For each tissue require better Brier loss than the training mean on train, source validation, validation and test. Both ordinary target roles must also beat the model's own mean and rank above chance. Compare filters or modes only within a source skill difference of 0.05. Never use internal holdout performance to define these gates. The three family fits have identical training records and stopping data. Require identical predictions and zero sum of signed gaps over the three rotations. This does not imply zero absolute gaps or superior generalization.

### Resumable rotation searches (#1685)

If the serial job times out, use `rotation_parts.py` with the same root, mapping, reference, history and rotation arguments as #1683. Add `--parts "$W/parts1685" --out "$W/filters1685"` and select exactly one of `--part 0` through `--part 5` for each separate job. Run `--join` after all six succeed. The six indices follow the original order of sources and rotations. The reducer checks component counts, checksums, identities, code versions, candidate ordering, saturation and the family training invariant. Supply the verified joint result to #1684. Keep a failed partial directory for diagnosis.

### Optimistic capacity bound for cattle and pig (#1686)

Run `python "$B/livestock_capacity.py" --intervals "$W/intervals1672" --projection "$W/projection1674" --out "$W/capacity1686.tsv"`. Compare the strict screen with an optimistic bound that ignores mapping uncertainty but still excludes every group with any historical contact. Check all 31 subsets of roles in each scenario. The comparison never assigns groups or uses activity measurements.

### Sensitivity to the source reference loss (#1687)

Run `python "$B/source_baselines.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --gates "$W/gate1635" --out "$W/source1687"`. Use the 20 archived draws. The source chromosome 1 calibration records come from the old source and reserve pools. Exclude every expanded group in any eligible training pool, stopping set or evaluation role of that direction. Retain the lowest index per remaining group. Verify full windows and exact sequence identities. Use per-tissue frequencies from these records as a single reference for both filters.

Report the difference in raw source loss and divide it by either the mean of the two training-mean null losses or the chromosome-calibrated loss. Decompose the original difference of relative skills into loss and denominator components using midpoint averages. Compare the 0.05 caliper only on normalized quantities. Require the existing learning checks on train, source validation, validation and test. No ZSV gate. This diagnostic on previously examined cohorts cannot provide independent confirmation.

### Source-scale sensitivity of archived comparisons (#1688)

Run `python source_sensitivity.py --root ARTICLE_023 --reference SOURCE1687/scores.tsv --out NEW_DIRECTORY`. The inputs are the frozen aggregate tables from draft 0.23 and the audited source comparisons. For macro results require the original train, source validation, validation and test gates. For individual tissues also require ordinary validation and test to outperform each model's own mean prediction. Keep the 0.05 caliper under each scale. For a common denominator use that denominator for both filter and supervision comparisons. Count each quartet once. A robust joint result requires smaller absolute filter effects for ZSV and both gap magnitudes, without worse external loss under either filter. The all-stop comparison covers three stopping rules for macro results and two for tissues. Report zero denominators separately from failed gains.

### Matched composition ablation (#1689)

Repeat #1684 with `--composition` and a separate output directory. Reconstruct GC fraction and adjacent CpG frequency from every original 300-base input. Require exact agreement with columns 0 and 1. Zero the 259 remaining columns before the usual training-only standardization. Keep input width, first-layer initialization, output width, optimizer, 50 updates, stopping set, seeds and all role assignments unchanged. Evaluate the same per-tissue gates, including the comparison with the model's own mean. Compare both within-role losses and changes for the same group when it switches role. This ablation tests the additional features together. It cannot attribute a gain to a particular motif.

### Matched frozen readouts on the internal rotations (#1690)

Run one job per model in `gc_cpg tissue_mlp nt_pre nt_random cad cad_random` with `python -u "$B/rotation_heads.py" --root "$D" --mapping "$P/paths/groups.tsv" --baseline "$R" --history "$W/history1680" --rotation "$W/rotation1682" --filters "$W/filters1685" --model "$model" --out "$W/heads1690/$model"`. Reconstruct the verified 0.12 representations of 6,168 active records. Use the corrected random PH extension in retry. Verify all five roles against that roster and require old panel records only. Use both strands of the same 300 bases, a padded 512-column input, ordinary training-only standardization for every column, identical 128-unit ReLU readouts and 50 full-batch AdamW updates. Preserve both initialization seeds, the 24 assignments, individual assay minima on source validation and common epoch 50. Require the same tissue checks and family invariance as #1684. Compare supervision modes and filters separately. Do not mix the 261-column rescaled controls with this matched series. The random encoders each use one realization. Frozen representations do not address prior exposure during pretraining.

### Filter and joint-supervision contrasts on each rotation grid (#1691)

Use `python "$B/rotation_comparisons.py" --grid "$grid" --out "$new"` separately for #1684, #1689 and each of the six #1690 grids. For pair rows all numeric outcomes are comparator minus family. A positive Brier or absolute-gap difference favours the family filter. Signed gaps are holdout minus ordinary loss. AUROC has the opposite direction of preference to loss. Divide relative counts by 281 to obtain exposure fractions. Keep both target roles and the source validation gate. The source skill tolerance is 0.05. Eligibility never depends on holdout performance.

For each interaction report the reduction in absolute filter differences under joint supervision, once per quartet. The filters flag requires matched learning between filters under both modes. The modes flag requires matched learning between modes under both filters. Require both for eligibility. Protection additionally requires strict reductions in sensitivity for holdout Brier loss and both absolute gaps, with no increase in holdout loss under either filter. For each of the two stops and their intersection, count eligible and favorable outcomes over six rotation and seed combinations. Count rotations where both seeds qualify separately. An empty eligible set provides no evidence about protection.

### One stopping epoch across the NT-v2 and Caduceus-PH pilots (#1692)

After #1623 and the two common-epoch audits, run `python "$B/encoder_common.py" --nt "$W" --ph "$W/cad1623" --out "$W/cross1692"`. Within each source species, origin, assay and optimization regime, take the earliest minimum of mean source validation Brier loss across both encoders, both filters and both supervision modes. Check paired assignments, history digests, head initialization, epoch counts and unexposed external families. Report both signed and absolute gaps and ZSV for all 128 readouts. Eligibility requires positive skill on training, source validation, validation and test, plus ordinary validation and test AUROC above 0.5. Compare this with per-assay selection, the earlier four-model minimum and epoch 20. Only the individually selected and last checkpoints carry archived per-tissue predictions. A single historical allocation cannot establish comparative robustness.

### Conditional intervals for the pilot (#1694)

Run `python "$B/pilot_bootstrap.py" --nt "$W" --ph "$W/cad1623" --composition "$W/composition1679" --source mouse --out "$W/pilot1694_mouse"` and repeat for human when its receipts are complete. Each original target role has one query per expanded group. Average squared errors across the four tissues within each query, then draw 5,000 multinomial resamples independently for validation, test and ZSV. Use the same draws for all models on that roster. Recompute absolute gaps inside each replicate. Report first arm minus alternative for every axis, including signed gap differences, marginal 2.5% and 97.5% quantiles and the fraction simultaneously improving ZSV and both absolute gaps. This fraction is descriptive. These intervals condition on the trained models and role membership, without multiplicity adjustment. They cannot establish uncertainty across training draws, donors or pretraining corpora. The audit never selects comparisons or epochs.

### Equal-epoch initialization and composition checks (#1695)

Repeat the #1694 command with `pilot_initialization.py` and a fresh destination. Within each encoder family, transfer direction, assay and tuning regime, select one epoch using the mean source loss across both initialization types, both filters and both supervision modes. Retain all 20 paired epochs. Differences are random minus pretrained. The matched flag requires learning in both fits and an absolute source skill difference at most 0.05. Each frozen random encoder still has a supervised readout.

Separately, fit the four columns of model predictions on validation to an intercept, GC count and CpG count. Evaluate this descriptive linear regression on test and ZSV forecasts. Pool residual and centered total sums of squares over tissues. An undefined coefficient of determination stays empty. This diagnostic uses no observed activity labels as regression outcomes, does not change predictions, and cannot determine the causal contribution of sequence composition.

### Timeout contingency for the human-source pilot (#1696)

Submit resume_ph1696.sh once from the original pinned Caduceus checkout on midas as an array with index 1 only, with afternotok on 26994_1 and cancellation on invalid dependency. Guard against other termination causes and interrupted output writes. The original loop verifies saved cells and skips completed work. Submit the same full audit after successful recovery only. Keep the primary audit dependent on the original array. One branch must cancel by dependency.

### Sensitivity of the liver ATAC observation to training choice (#1697)

Run `rotation_priorities.py` with the #1690 arguments, omitting model and setting a new output directory. For each of 20 draws use one permutation of the eligible union, restricted separately to each rotation and filter. Use 550 mouse training records, the original 150 stopping records and unchanged human targets. The 512-column GC/CpG network predicts all four ATAC outputs. Retain the liver output at the source minimum and final epoch. Reuse an identical family fit across rotations after verifying training order, stopping records and evaluation roster. Predictions, training assignments and fit summaries permit independent replay. Treat the observed advantage as exploratory. For uncertainty conditional on fixed forecasts resample the 281 intact matched triples, sharing multiplicities across methods, roles, rotations, seeds and stopping rules.

### Quantitative internal rotations (#1698)

Use the same historical rotations as the promoter heads. The panel check validates 12 assignments, 5 roles and 8 tracks. Each row partitions the denominator into zero, 1–9, 10–19 and at least 20 ends. The internal holdout reuses historical groups.

```bash
panel_args=(--root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --history "$W/history1680" --rotation "$W/rotation1682" --filters "$W/filters1685" --targets "$W/quantitative/targets")
python "$B/rotation_panel.py" "${panel_args[@]}" --out "$W/panel1698"
```

Use the frozen panel above for #1700. Slots 0–5 cover GC and CpG, 6–11 BPNet-lite. Within each set, alternate human and mouse as source for rotations 0, 1 and 2. Each slot contains both filters, both starting states and three supervision modes. Each fit uses 20 epochs of ten batches. Check the slot manifest before consuming any results.

```bash
python "$B/rotation_profiles.py" "${panel_args[@]}" --preflight "$W/panel1698" --slot "$slot" --out "$W/profiles1700/$slot"
```

For #1701 run one replay on the same node after each successful slot. The 2,560 output rows per slot describe the complete histories. Weight replay checks selected and final predictions. Common stops use recorded histories. The eligibility flag is learned. The older pass_skill value includes the internal holdout and is for diagnostics only.

```bash
python "$B/rotation_profile_replay.py" "${panel_args[@]}" --preflight "$W/panel1698" --base "$W/profiles1700" --slot "$slot" --out "$W/replay1701/$slot"
```

To compare audited rotations, run rotation_profile_effects.py --base "$W/replay1701" --out "$W/effects1702". Use --composition with a separate output directory for a preliminary control after slots 0–5. Positive differences favor family over 7/25, joint over separate, or BPNet-lite over composition for the corresponding axis. Interaction rows subtract the joint filter difference from the separate one. A protective interaction requires smaller absolute filter effects for all three outcomes and no increase in holdout loss under either policy. The gain column is independent of eligibility. Match every pair indicated by the axis before counting a gain.

### Fixed-query eligibility without conditioning on ZSV (#1703)

After the #1648 replay, check one draw at a time. Require the registered host and assignment for every row. The eligible column uses the four non-ZSV roles and a source skill tolerance of 0.05. The interaction requires all four pairwise checks. Legacy and added quantify the effect of removing the external criterion. Do not select by gain or use a legacy match as the primary denominator.

```bash
python "$B/fixed_eligibility.py" --preflight "$W/fixed1640" --folder "$W/draw1648_$i" --out "$W/eligible1703_$i"
```

Use --diagnostic only for the separate orthrus-1 pilot, which cannot enter the kraken series.

### Recount the 20 historical paired refits (#1704)

Run refit_eligibility.py --base DATA --out FRESH with the archived gate1635/pairs.tsv and paired_summary/draws.tsv under DATA. The 1,440 primary filter pairs use the intersection across all three stopping rules. The 2,160 quartet rows use one entry per stopping rule and four fits. Keep the primary binary NT average separate from the quantitative level and shape outcomes. The legacy column includes the external check. Only matched is used for the current comparison.

### Fixed-query variation (#1705)

Once every #1648 replay and #1703 eligibility report is complete on the registered series, run the following command on a separate checkout.

```bash
python "$B/fixed_variation.py" --base "$W" --preflight "$W/fixed1640" --out "$W/variation1705"
```

The scores table gives median, sample standard deviation, range and sign reversals across draws 1 through 10 at each fixed seed. The unresampled reference appears separately. In starts.tsv, change is the value at 164001 minus the value at 15520 on exactly the same draw. Reversals require opposite nonzero signs. Neither statistic estimates variation across independent target families. Use one metric such as zsv when counting gains or matches. For interactions, reduction measures use the magnitude of the filter effect, while the other columns describe signed differences of contrasts. Zero eligible pairs give an undefined conditional rate.

### Equal training support (#1706)

The fixed-query resamples hold exposure constant but may have different numbers of distinct promoters. Compare the same two policies under an additional multiplicity constraint. For each draw and species, retain the hashFrag number of distinct records. Adopt its full count histogram unless a protected high-copy bin requires additional records. For each added bin of size k replace k−1 doubletons with one k-fold record and k−2 singletons. Preserve all protected positions and maximize retained group counts before filling excess positions. No labels enter these choices.

```bash
python "$B/fixed_support.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --preflight "$W/fixed1640" --out "$W/support1706"
```

Check the output ledger and both assignment tables. Never refit a row with reuse=1. The original slot zero is unchanged and remains a separate reference.

### Balanced training and replay (#1707)

Use one job per draw 1 through 10 on kraken after the corresponding original fit. Replay all 24 sets of predictions from saved weights. Each draw trains 12, 18 or 24 models depending on exact reuse. Never reuse a common epoch chosen with different members of a quartet.

```bash
python "$B/fixed_support_fit.py" --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" --preflight "$W/fixed1640" --support "$W/support1706" --targets "$T/targets" --original "$W/kraken1641_$i" --draw "$i" --out "$W/balanced1707_$i"
```

The fits table points to the original folder when reuse=1, and to the new draw folder otherwise. The observed table stores per-model outcomes. The scores table uses the same eligibility rule as #1703 and keeps a single interaction per quartet.

### Stop sensitivity of the encoder pilot (#1711)

```bash
python benchmarks/dna_leakage/pilot_stopping.py --nt "$W" --ph "$W/cad1623" \
  --cross "$W/cross1692" --out "$W/stopping1711"
```

For each of 64 paired curves the 20 rows use fixed reference epochs. With H for hashFrag and F for family exclusion, the selected effect is H(e) minus F(e) plus the change from e to the selected H checkpoint minus the corresponding F change. Compute this separately for loss and for each signed and absolute gap. Each row repeats the same source-selected comparison. Use the eight-model source minimum as a common reference within each panel. Do not select among epochs based on target outcomes.

### Frozen PH initialization control (#1712)

On the #1623 GPU environment run once per source, mouse for ATAC and human for CTCF. Each direction has 48 fits including eight reused from the original pilot. Cross the pretrained encoder and random seeds 1559, 171210, 171211 with readout seeds 15520, 171201, 171202. Fix the 15520 minibatch order and the full paired allocation. Keep all starts, including those failing to learn. This is a sensitivity analysis on one panel.

```bash
python benchmarks/dna_leakage/ph_starts.py --root "$D" --mapping "$P/paths/groups.tsv" \
  --baseline "$R" --checks "$W/ph1622" --pilot "$W/cad1623" --source "$SOURCE" \
  --out "$W/ph1712_$SOURCE"
```
