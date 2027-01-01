# AGENTS

## Main MDs

| File | Role |
|------|------|
| `todo.md` | Task status (TODO / READY / RUNNING / BLOCKED / FAILED / RECOVERABLE / COMPLETED / SKIPPED) |
| `method-decision.md` | Method choices + rationale |
| `artifact-registry.md` | Register every generated deliverable |
| `queue.md` | Large local CPU/RAM/GPU job registry (PID, ETA); see `local-job-queue` rule |
| `monitoring-report.md` | Job monitoring output |
| `docs/adapt.md` | `@adapt` Caduceus-prep overview |
| `docs/caduceus_format.md` | Caduceus fine-tune format notes |
| `metrics.md` | TorchMetrics suite for Caduceus/expression epoch logging |
| `wiki/conversion.md` | raw → data_ready conversion |
| `wiki/legnet_conversion.md` | raw/BED → legnet_ready (230 bp human_legnet) |
| `wiki/split.md` | raw+ready → `src/splits` folds |
| `src/preprocessing.py` | `@adapt` entry (ready panel) |
| `src/legnet_preprocess.py` | `@legnet-adapt` entry (promoters → 230 bp TSV) |
| `src/legnet.py` | `@legnet` train (`python -m src.legnet`) |
| `src/legnet_demo_metrics.py` | LegNet post-hoc test metrics summary |
| `src/get_mpra.py` | TPM → LegNet 18-bin soft-classification fractions (`python -m src.get_mpra`) |
| `src/splits/main.py` | `@split` dispatcher (`python -m src.splits.main`) |
| `src/splits/sbs/` | Split-by-similarity core (FNA→distance→assignment) |
| `src/splits/gc.py` | GC SBS strategy (`split-predict type=gc`) |
| `src/splits/hashfrag.py` | hashFrag homology strategy (`split-predict type=hashfrag`) |
| `src/splits/pangenome.py` | Pangenome contingency (`split-predict type=pangenome`) |
| `src/splits/pangenome_native/` | C++ repeat/contingency graph for pangenome |
| `splits/hashfrag.md` | Caption for hashFrag orthogonal split |
| `splits/pangenome.md` | Caption for pangenome contingency split |
| `wiki/sbs.md` | SBS architecture contracts |
| `src/caduceus.py` | `@caduceus` fine-tune (`python -m src.caduceus`) |
| `src/hydra_pipeline.py` | `/pipeline` Hydra orchestrator |
| `src/pipeline/rerun_aligned.py` | `/pipeline` `rerun=true` (aligned suite) |
| `runs_aligned/` | Aligned reproducibility out root for reruns |
| `runs_unif/` | Unified aligned outs: `runs_unif/{model}/run{i}_…` |
| `src/runs_unif/` | Unified continue orchestrators |
| `src/hydra_train.py` | `/train` Hydra entry (LegNet/Caduceus) |
| `src/tb_logging.py` | Dual SummaryWriter + TensorBoardLogger |
| `src/metrics_logging.py` | `metrics.md` TorchMetrics helpers |
| `src/train_viz/` | `@train-viz` figures (`python -m src.train_viz`) |
| `src/ready_analysis.py` | `@analyze-ready-data` EDA (`python -m src.ready_analysis`) |
| `src/runs/caduceus_full.py` | `@caduceus-full` orchestrator |
| `src/sbatch/` | SLURM wrappers → `src/` modules |

Prefer `docs/artifact-registry.md` when `docs/` exists.

## Caduceus data pipeline

```
raw / reformat
      │
      ├─(Caduceus-like)──► @adapt ──► @split (regions + TPM) ──► @caduceus
      │
      └─(other)──► @data if missing → convert/regionize
                      │
                      ├─ need Caduceus windows? ──► @adapt ──► @split ──► @caduceus
                      └─ already region-split? ──► align predictions (TPM; no gene→0) ──► @caduceus
```

- **`@split`** assigns **genomic regions** and **linked predictions** (TPM by default) to train/val/test per `splits/*.md`. Does not invent data.
- **`@adapt`** builds CDS±10 kb DNA windows + continuous TPM via `src/preprocessing.py` → `data_ready/` / `ready/`. Runs **before** `@split` when input is Caduceus-like.
- **`@legnet-adapt`** builds TSS-centered 200 bp CRS + lentiMPRA adapter stitch (230 bp) + TPM via `src/legnet_preprocess.py` → `legnet_ready/` for human_legnet. Does not assign project folds.
- **`@legnet`** trains human_legnet via `src/legnet.py` on `legnet_ready/*.tsv`; writes Caduceus-like `logs/` for `@train-viz`.
- **`@caduceus`** trains/evaluates on region folds + labels; epoch logs must follow **`metrics.md`**.
- **Linkage:** every region has a prediction; region with no gene → prediction **0**.
- **`@caduceus-full`** writes/executes `src/runs/caduceus_full.py`: **no adapt** (uses `ready/`); `/split` (M1 TPM + M2) → `/caduceus` ×2 → `/train-viz`. Re-runnable without subagents. See `.cursor/skills/caduceus-full/SKILL.md`.

## `splits/{}.md`

One file per split strategy (e.g. `splits/random.md`). Shared shape:

| Section | Content |
|---------|---------|
| Frontmatter | `id`, `name`, `aliases` |
| `# Description` | What the strategy does |
| `# Split` | Roles for `train` / `validation` / `test` / `zero_shot` (and extras if any) |
| `# Implementations` | Per-model blocks: `name`, `url`, `paper`, `split_location`, `run`, `notes` |
| `# References` | Sources |

More `splits/*.md` files will be added; keep this structure.

**Training advances:** If the target model supports extras (cross-validation, leave-one-out, etc.), implement them in **both** `@split` and `@caduceus`. Do not document in split MDs only.

## Conditional rules

- **Model training** — read and follow [`.cursor/rules/model-train.mdc`](.cursor/rules/model-train.mdc) when asked to train or fine-tune a model (e.g. Caduceus).

## DNA leakage benchmark

- Read [the protocol](benchmarks/dna_leakage/README.md) before changing a split, task or model. Extend this section, the protocol and regression tests in the same commit when adding an evaluation pathway.
- Check every input ID exactly once, actual sizes, classes, sample origin, fixed holdout and train exposure in validation and test separately. For random controls, declare permitted family overlap. For chromosome-out, isolate chromosomes before windowing, verify coordinates, crossing intervals, reverse complements, aliases and linked labels. A one-chromosome panel cannot support this test.
- Distinguish upstream hashFrag from this repository's legacy per-ID validation carve and from a replay of saved groups. Save groups and assignments. Keep a failed/infeasible split in the denominator. Never silently switch to random.
- Freeze targets, independent RNG streams, evaluation IDs, budgets and selection criteria. Require an attainable control and task-specific training check before interpreting a small effect. Flag underfit, ceiling, shift and inconclusive results separately. Never tune on test or external metrics.
- For architecture comparisons pair the initial weights within architecture, example order, exposure arms and queries. Report each output head separately and record which labels the model saw. Separate pretraining overlap from supervised leakage.
- Record commands, commit, environment, manifests, per-epoch traces, predictions and final weights in a fresh run directory. Keep protected materials, large artifacts and credentials outside Git. Register reproducibility or split defects on the project board as soon as found.
- For the paired 50k replay, preserve historical mask generation only in replay_site.py. Verify the input digest, equal counts, fixed test IDs, held pairs and representative nearest-neighbor ties against the archived outputs. Do not mix this replay with independent-stream simulations.
- Preflight every planned seed and exposure arm before fitting. In the non-identical mutant probe, resample zero-edit descendants from the same stream until changed. Study exact copies only in a named control. Retain failed runs separately.
- Always report ZSV score and validation minus ZSV together, plus test gap and separate val/test training-relative counts. Reverse the sign for losses. Check ZSV against all other partitions, including RC, ancestry and all available interval and similarity information. Reject contaminated ZSV for ranking.
- For archived genomic windows, join overlapping intervals, linked loci and exact 41-mers on either strand across all damage levels before freezing ZSV. This retrospective screen cannot certify remote homology absence.
- Use train-only fit gates per active head and report all unmatched seeds. Retain fixed-budget endpoints and the unexposed arm. Never substitute a later ZSV maximum.
- Report rare-site prevalence, positive-class recall/F1, average precision and macro-F1 by role. Flag zero recall even if the ZSV gap is small. Compute class weights only on training rows.
- For aligned identity experiments hide ancestry from group builders, include a threshold sweep for hashFrag, report infeasibility and mark fixed-origin substitution simulations separately from indel or genomic evaluations.
- For shifted windows track the current label coordinate frame, reproduce historical derivatives first and preserve within-record randomness. Never overwrite archived inputs.
- For aligned-similarity claims require a shifted-origin negative control, an independent panel and a learner beyond 1-NN. If the learner loses sensitivity after a shift, interpret family overlap independently of the gap.
- Evaluate LOO against family deletion with an equal-budget control. Log contamination injections separately from valid ZSV. For fold-wise predictions use disjoint test and ZSV families and no threshold selection.
- Register every active benchmark in registry.py and put regression tests under benchmarks/dna_leakage/tests. Report planned or incompatible combinations explicitly. Run the critical CLI examples and the main suite separately before integration.
- Use cyclic identity only on synthetic circular controls. Reuse fixed folds and report infeasible allocations.
- For multi-task comparisons freeze the stress folds, validate saved neighbors and compare signed gaps only within the same metric. The binary proxy has no biological interpretation.
- Change one random stream at a time in the archived replay and inspect the composition agreement histogram for all rows.
- Verify weights and every saved 50k prediction for each stream policy. Compare archived nearest-neighbour metrics only for historical labels.
- Run both benchmark and repository tests. Report missing archive fixtures explicitly and keep failed integration cases visible.
- For new hashFrag comparisons opt into hashfrag_validation=group and audit ancestry separately. Reproduce historical runs explicitly with legacy. Never divide a group to satisfy a quota.
- Compare native allocator quotas in tokens and forward records. Preserve input order, verify strand mappings and report the symmetric difference in test IDs.
- Compare a rule audit with learned models separately. Keep the 0.5 cutoff primary and calibrate diagnostic cutoffs on internal validation only.
- Use quota.allocate_checked before new benchmark fits. Track actual and target sizes, largest block, prevalence and infeasibility. Never reroute a failed quota to a row split.
- Freeze ZSV using source information alone. Fail on any new post-augmentation link to development. Never select a different holdout in response to a score.
- Do not use the historical chr22 ZSV to rank methods. Deduplicate development inputs on both strands, restore membership before assigning groups, and retain every failed setting.
- Use one exclusion list across all versions, preserve all original ZSV IDs, and check remaining components before training. An incomplete run is excluded in full.
- Keep inherited and rescanned masks as different outcomes. Original masks and logged edit replays must agree before fitting.
- For retrospective strata reproduce the source ID order including ties. Use explicit stable ordering in new audits.
- Never feed Compara family labels into sequence-only splitters. Freeze families across replicate panels, verify exact translations and quarantine identical prefixes, strand matches and shared 41-mers across families.
- Keep sequence-only methods blind to Compara. Compare all eligible arms on the same external families. Report failures and directional gaps by task and relation separately.
- Store legacy scripts, source data and report downloads privately. Capture historical inputs once, verify digests and every aggregate against archived JSON from a clean checkout.
- For the coding control remove only validation relatives, match same-species controls outside all evaluation families, and average repeats within each panel.
- Exact copies are permitted only in named controls, verified by exposure counts. Never combine this curve with realistic estimates.
- Read PROTOCOL.md before ranking splitters. Freeze a new confirmation cohort and record the commit before opening any scores. Prior panels remain exploratory.
- Use organism and assembly with chromosome keys. Validate closed genomic spans. Development chromosome holdout and external family holdout are distinct claims.
- Keep full-protein identity as an auditor-only covariate. Compare pre-allocation recovery within identical family sets and report links across annotated components.
- For the zebrafish extension exclude every development component via the full three-species graph, plus all previous prefixes, overlaps and shared 41-mers. Study the stronger union as an exploratory extension only.
- Check both code classes on train and compare GC3 against the train-only intercept on identical ZSV rows before interpreting any coding-panel gap.
- Audit giant components even when infeasible. Count each non-self edge once after merging both strands and both directions.
- Use nested panels as size controls only. Never count them as new independent replicates.
- Average assignment repeats within the original panel. Canonicalize component IDs before random tie breaking and never modify frozen external families.
- Run original pipeline integration tests in a fresh git archive via io_fixture.py. Keep all synthetic target values and repeated loci out of biological evaluation, benchmark inputs and real data paths.
- For tiny splits verify file identity on one filesystem and across devices. Keep a copy fallback when links are forbidden.
- Read EXPRESSION.md before any external RNA evaluation. Keep external families, assays, species effects and assignment seeds distinct.
- Never use a missing assay as zero. Check facet order, identifier uniqueness, prior components, spans and both crop orientations before any fit.
- Replicate targets never enter fitting. Report primary and replicate gaps separately, with train-only species intercepts. Do not average signed gaps before computing absolute gaps.
- Separate annotation-assisted MGI groups from the Compara oracle. VGAE sees development sequence counts and an unlabelled kNN graph only, never targets or ZSV.
- Replay all predictions before matched deletion. Remove controls from train-only families and record remaining GC distance and zero-exposure panels.
- Distinguish neighbour averaging from projection and latent compression. The post hoc skip variant is exploratory and cannot be selected on ZSV.
- Before promoter training verify assembly digests and cDNA start concordance. Exclude linked families as a unit and report lost external records.
- Use nucleotide rather than peptide features on TSS windows. Report the exact retained panel and any changes relative to coding experiments.
- Compare every active global CNN head at the same criterion. Preserve unmatched arms and verify independent encoders reproduce single-task controls.
- Audit indivisible 80/10/10 quotas exactly and restrict all partial comparisons to common panels.
- Use development covariates only for allocation. Compare balancing with its own first feasible proposal.
- Keep mixed graph panel seeds 14605–14609 held out from parameter choice. Count all pairs, including incorrect joins.
- Require a separate external skill check for tissue specificity, including both species and assay versions.
- Repeat masking changes only the splitter input. Keep raw predictor, ZSV membership, and thresholds fixed.
- Preserve internal dots in invertebrate IDs. Audit components again whenever taxa are added.
- Check transfer skill and training recovery separately for each eligible clade. Preserve all failed assignments.
- Report calibration intervals on paired differences in gaps and check train fit separately from transfer.
- Inspect predictive variance, mean bias and covariance before attributing a negative regression gap to leakage.
- Check parent and descendant corpora on both strands. Require identical scratch replays before interpreting transfer.
- Check all modules without imports before pushing optional model changes and run actual training tests with Torch on CTLab.
- Use 1 byte per nucleotide for byte-based substring screening and test both 8- and 64-bit inputs.
- For spatial networks retain unmatched training outcomes and report the active-head threshold per exposure.
- Check accepted species counts before model fitting. Match CDS and peptide coordinates and preserve the original locus string.
- Record infeasibility and heuristic failure separately. Keep the original result beside any exact rerun.
- Do not call assembly units chromosomes until chromosome arms have been reconciled. Record the role of ZSV separately.
- Treat real locus isolation as a proxy and reserve independent target families before fitting any source or adaptation step.
- Strip both 15-base adapters before searching both strands. A 32-base match alone is insufficient.
- Record uncovered bigWig bases. Never treat smoothed fold-enrichment tracks as original count data.
- For fixed queries replace exposed source records at equal size. Report signed weak effect recovery separately from aggregate error.
- For K562 check both the broad locus proxy and strict overlap plus 41-mers. Separate the external screen from development grouping.
- Check upstream ENCODE experiment audits before fitting. Treat missing profile support separately from low signal.
- Use train-only continuous target scaling and profile baselines. Evaluate each epoch and read back every fixed final checkpoint. Never mix pooled fold signals with raw counts.
- Use k562_verify.py after all three runs. Check alternate assays separately and require one prediction per insert and final epoch.
- Screen previous Compara, RNA, fly/worm and K562 data before sampling new pairs. Retain the graph-specific crossing audit and capacity per relation.
- Never attribute the entire cross-domain validation gap to leakage. Replay matched memory ablations and the same-domain external counterfactual.
- Validate species-specific chromosome labels against assembly headers before family sampling.
- Average matched assignment seeds within panels and report coverage even if some quota attempts failed.
- Screen capped survey hits again using uncapped reporting before accepting isolation.
- Never accept a partially written survey audit unless its signed score manifest verifies.
- rev=0 still contains separate reverse-oriented IDs. Enforce one coordinate and one canonical 200-mer per insert before selecting K562 panels.
- Use unique/ as the experiment root for all reported K562 training and replay. Require exact strand-independent uniqueness across all roles.
- Use only common training inserts as labelled target support. Distinguish cell-context, laboratory and replicate transfer from simulated population transfer.
- Do not drop infeasible historical attempts. Report the nested size sensitivity separately without counting its families twice.
- Audit all panel-specific GC3 null failures at fixed panel membership before interpreting pooled gains.
- Retain epoch 20 uncalibrated estimates as primary. Report extra calibration labels and predictor attenuation separately.
- For alternate-track rescoring, the no-label baseline must use the primary training response. Unit-test a shifted alternate assay.
- Keep the post hoc validation-tuned unthresholded retrieval probe separate from the locked fixed-threshold experiment.
- Never pool the exploratory validation-choice worlds and locked replication. Record both endpoints and the no-family control even for a failed replication.
- Verify script entry points as well as direct module calls when joining secondary measurements.
- Report scalar skill and profile shape skill independently. Do not rank BPNet profile transfer when it fails the mean-profile comparator.
- Maintain REQUESTS.md alongside the Vikunja task history. Record uncovered requests and defects before interpreting evidence.
- For tissue panels verify primary assemblies, curated transcripts, track processing and MD5. Screen family identity before splitting. A peak call is a binary endpoint.
- For the tissue comparison exclude prior connected families from ZSV. Reserve identical evaluation queries across interventions. Do not mix tissue or direction counts into the panel count.
- Keep target val/test/ZSV fixed and screen replacement families before using them. Count non-comparable arms explicitly.
- Use the 0.6 capacity amendment (60 external pairs in each of five panels) instead of shrinking the entire experiment to 300 pairs.
- Follow TISSUES.md before scoring. Tissue labels must come only from the corresponding ENCODE peak sets.
- For tissue heads match every output on train alone and retain epoch 250 independently. Never tune on ZSV.
- Do not conflate hashFrag threshold sensitivities with a successful 7/25 or 5/20 run.
- Separate target mean, offset recalibration, no adaptation and end-to-end updates. Never use query outcomes for fine-tuning.
- For the reduced tissue sensitivity retain 125 ranked sources, including reserves. Preserve short and constant cells in the manifest.
- Before reporting tissue scores, check every candidate pool, failed quota, first match and support permutation with tissue_replay.py. Require exact cohort membership and per-assay Brier replay within 1e-12.
- Permute only the auxiliary block on training rows. Report the unmodified assay only. Keep the matching threshold on all eight outputs.
- Record each regularization arm separately. Select checkpoints only on ordinary target validation or source support counterparts. Keep a fixed-budget baseline and never use ZSV for selection.
- Compute discrimination before adapting. Retain one-class strata without imputing AUC. Separate between-species prevalence shifts from excess loss on individual loci.
- For the real tuning sensitivity pair heads only if both source skills are positive and within five percentage points in each exposure arm. Report coverage before interpreting the subset.
- For the adult Figshare matrix retain only full, unique and reciprocal same-autosome chain blocks under the provisional mm9 coordinate convention. Keep raw counts separate from IDR calls.
- Compare the exact interval digest across platforms. Round only exported descriptive replicate correlations to ten decimals, never the counts or coordinates.
- Treat pooled tissue fits as follow-up analyses of the same families. Hide all target support and both source controls from grouping. Never count the five initializations as independent datasets.
- Report all three ordinary validation losses and their own signed and absolute gaps on pooled tissues. Separate random source selection optimism from the matched chromosome and target references.
- Treat the twenty pooled source permutations as dependent sensitivity checks. Lock the network initialization and target cohorts, and disclose the capacity of each pool.
- For the new tissue audit exclude every 0.6 role and prior homologous family. Keep historical development and unseen target components distinct. Apply NEW_FAMILIES.md before reading scores.
- Report external-family rather than unseen-genome inference for DNA language models. Validate frozen file digests and average strands before fitting heads.
- Validate all SHA-256 pins for exact length before submitting encoder jobs.
- Require the CPU scan to agree with the reference through all 16 layers before extracting any Caduceus-PH representation. Never claim pretraining isolation on human sequence.
- For external_fit require positive skill against the training mean across all roles and AUROC above 0.5 on validation, test and ZSV. Preserve failures and distinguish target from source validation. Never select by test or external score.
- Exercise non-square channel and sequence dimensions against the reference before scheduling a full CPU run.
- Reuse one Poisson multiplicity per component across species, roles, arms and tissues. Do not equate repeated fits with independent evidence. Save null skill failures in the output.
- For the new cohort report all BLAST HSPs and the predeclared coverage screens. Keep exact sequence, identity and annotation checks separate.
- Require skill within 0.05 on withheld source promoters for both comparisons of joint and separate heads. Expose unmatched rows alongside the interactions. Only compare architectures within the same feature representation.
- If any external promoter has a BLAST HSP, remove all members of that component in the secondary screen. Keep the primary analysis fixed.
- Keep PAV decomposition diagnostic. Fit calibration parameters on separate support only. Never pool repeated orders as independent data.
- Estimate head sensitivity with shared family multiplicities and matched weight seeds. Preserve failed fits and compare all draws before interpreting any matched subset.
- Retain 7/25 as locked. Label the paper-informed 7/60 follow-up exploratory on already scored families. Distinguish shared allocation from a native workflow.
- Rebuild groups when increasing input width. A coordinate screen only provides an upper bound on the number of clean queries. Include both flanks and the maximum shift on both sides.
- Run matched_protocol.matched before a paired comparison and audit_coordinates on the entire input plus possible shifts. Separate native and matched protocols. Unknown pretraining overlap limits claims to supervised roles.
- Report a mixed test by candidate similarity and observed kin. A within-query association across reused source orders is descriptive and cannot identify the effect of replacing one row.
- Treat swap tests on previously viewed queries as exploratory. Preserve the same 549 background examples and initialization per pair. Compare the focal error change against unaffected queries and external error. Never remove failed fits.
- Keep the reference panel separate from the model registry. An unexecuted architecture is a benchmark target. Use fold-specific availability checks and separate native performance from matched comparisons.
- Build the model matrix from digested results. Distinguish score rows from independent units, infeasible allocations and proposed models.
- Match all case, control, family and background identities across representations. Extend embeddings only for missing sources and check common sequences numerically before training.
- Keep simple composition baselines at the same head width. Fit any residualization on training records only. Multiple downstream seeds do not replace independent random encoder draws.
- In a random-encoder sensitivity analysis pin the seed and verify distinct feature matrices and model digests. Cross each encoder draw with identical supervised seeds and roles. Summarize the spread across encoders separately from head initialization.
- On nodes without g++ stage the portable PH build with a pinned manifest and retain the numerical reference check on the worker. Use a new output directory for each retry and preserve failed logs.
- Keep inspected cohorts separate from the prospective PH replication. Enforce the predefined track, donor, exposure, composition and power requirements in REPLICATION.md. Record infeasible designs and amendments explicitly.
- Keep the ENCODE tissue and primary-cell screens separate. Count distinct biological replicates inside each released file and report audit exclusions before processing peak labels. Do not combine donors ad hoc.
- Bound the number of eligible new test pairs before running the replication. Count unused gene families before merging into blocks. Do not recover nominal power by resampling donors or transcripts of a used gene.
- In the external liver sensitivity keep the age-filtered samples separate from published all-donor consensus. Group repeated mouse IDs and require reciprocal assembly checks. Never treat these new experiments as unseen gene families.
- For cross-build transfer require reciprocal full-block mapping, orientation-correct reference identity and nonoverlap. A coordinate-only pass cannot authorize a matched-label comparison. Audit the selected allocation by role separately.
- Distinguish exposure of a short target from contact through either full flank. For FOLD_1 also verify the published test anchor and the maximum training shift. Keep native anchors separate from centered historical scenarios. A coordinate audit cannot certify the exposure of individual teachers or the distilled student.
- For a wider context verify the exact original center and audit full inputs including all shifts. Keep coordinate and exact-match attrition distinct. Recompute the candidate graph and roles before evaluating any splitter. Report the largest connected component so transitive repeats remain visible.
- Separate direct similarities from connected-component removal and from measured response to a relative. Longer exact strings in the flank sensitivity do not revise the original allocation.
- Separate last and source-selected epochs in reproducibility audits. Verify ordered assignment IDs, target summaries and exact within-platform repeats. Report CPU sensitivity rather than pooling hardware as biological replicates.
- Verify liver technical replicate groupings through sample descriptions. Drop entire failed mapping blocks. Reject missing chromosomes, sentinel labels in active roles, mismatched assays and disjointness failures before fitting.
- Never convert an unmeasured chromosome into all-negative labels. For these liver assays exclude chromosome X components on both sides. Retain the failed 550-source cell alongside any separate matched-size sensitivity.
- For donor-level probabilities fit the training mean frequency and score individual binary calls. Keep equal donor weighting and both checkpoint policies. Do not combine source and target labels to decide stopping or eligibility.
- For paired liver resampling keep a common multiplicity for each full block, even across species and arms. Preserve budgets by conditioning on joint membership strata. Leave an animal out with both technical libraries. Keep the donor and family sensitivities distinct.
- Check independent-source capacity before acquiring new outcomes. Preserve the full MGI and NCBI paths through excluded genes, separate official symbols from synonyms and distinguish database screening from use in an actual training set. Keep human chromosome 22 reserved.
- Separate a possible historical link, actual train exposure and a measured effect on loss. Recheck old predictions before exclusion. Preserve bootstrap multiplicities and remove all affected external blocks. Recompute skills and signed gaps, keeping the original model and selection frozen.
- Count non-overlapping native scoring anchors before choosing families or opening outcomes. Distinguish the maximum feasible packing from grouping all connected intervals. Report separate coordinate ceilings with short and extended historical inputs.
- Verify the full indexed paired grid before summarizing stored refits. Keep conditional remasking separate from independent reallocation and resampling.
- When expanding the liver graph, rebuild exclusions and paired resampling strata before fitting. Keep the original marker set and seeds, and report both checkpoints. Enforce isolation of source selection and ZSV for all filters. Only the family filter also removes ordinary validation and test relatives.
- For reciprocal tissue refits, guard selection and ZSV in every arm before feature scaling. Reuse group multiplicities across methods and directions, maintain the paired budgets and distinguish fixed-prediction resampling from full refits.
- Verify any frozen feature extension against the source seed and model, check numeric overlap on existing examples, and require complete matched ID coverage before fitting different heads.
- For matched heads fix the allocation across models and modes, including full train and role indices. Compare single-assay and joint readouts under the same seed and update count. Separate nominal parameter counts from effective inputs. Report both the unfiltered and comparable-skill contrasts.
- Check the PH scan manifest or compiler before opening a run directory. Supply the verified portable scan on mixed worker pools. Verify its source and shared object before use.
- Keep target support outside every possible source and evaluation group across filters. Mark support calibration as few-shot transfer even when the external query families remain unseen. Never use evaluation-side isotonic fits for prediction.
- Always check individual tissue outputs alongside macro averages for matched heads. Reconstruct the same held-out predictions and report failed tests and undefined AUROCs without reselection.
- Link quantitative inputs to the exact parent analysis and all biological replicates of each locked peak track. Retain the QC flags and distinguish strand-aware aligned end counts from normalized signal, controls and experimental replicates.
- For quantitative tissue targets verify the complete profile lock with profile_panel.py. Never train from a partial inventory. Preserve zero-count windows in level scoring and mask empty shapes separately. Keep the BAM index depth denominator explicit.
- Verify the original tracks.tsv and profile_inputs.tsv in git archive HEAD, not only in a local working directory. Compare every accession and quality flag to the frozen 0.6 tissue manifest before rebuilding the panel.
- When auditing frozen NT weights distinguish encoder seeds from fitted readout seeds. Confirm pooling on the original seed, validate full assignment identity including bootstrap multiplicities, and keep failed learning checks in the denominator.
- Recompute quantitative learning checks for each tissue and endpoint. Carry profile coverage and undefined roles through every draw. Count repeated bootstrap indices with their multiplicity. Forbid record overlap across roles and use the graph-level checker separately.
- Verify profile bin and strand order, zero coverage, inactive outputs and the replayed final checkpoint. Hold out target labels from both optimization and epoch selection. Keep the 300-base adaptation distinct from native-context BPNet.
- Replay every ordered assignment against the 0.12 reference and check half-open intervals and reverse complements across complete role pools before opening quantitative outcomes. Never substitute data in a missing library or an unavailable checkpoint.
- Keep the numerical positive control independent of experimental measurements. It exercises optimizer and split scoring only. Never count its repeated output channels as biological validations.
- Measure replicate agreement only within a single locked analysis. Report both the covered intersection and union, retain zero counts in level metrics and never assign perfect agreement to a singleton or an empty comparison.
- Resolve the tracked code revision before writing scores. Publish the manifest last without overwriting existing files. A manifest is a completion marker only after validating its linked digests. Preserve incomplete runs for diagnosis.
- Before interpreting adaptation, replay the frozen checkpoint on common indices and match the backbone, readout, ordered role indices and minibatches. Require a changed backbone hash only in trainable modes. Report held-out skill separately from zero-shot loss and validation optimism.
- Audit both transfer directions against the same ordered design and record all tissue and macro scores before making a comparison. Check selected and final epochs separately, preserve failed learning gates and report the two external loss contrasts alongside the interaction in absolute gaps. A source-skill caliper is a sensitivity analysis.
- For quantitative fits, replay every retained checkpoint on the fitting node. Reconstruct train-only scales and coverage, verify the ordered roles and independently recompute the loss tables. Report a missing source-selected shape as unavailable. Never substitute the final forecast or count an identical selected and final checkpoint as two replicates.
- In quantitative replays keep assigned_train_n, unique_train and endpoint train_n distinct. Exercise real allocation fields with repeated indices and incomplete coverage before scaling a pilot. If a replay fails after training, preserve the fit and rerun only verification on its original host.
- Keep depth diagnostics at the pair and window level. Reconcile observed shape divergence and denominators with the original replicate report. The conditional expectation under exchangeable ends is descriptive. Keep negative differences and do not use it to choose tissues, split filters or checkpoints.
- Keep NT refits paired on component multiplicities, initialization and minibatches. Preserve the original separate source selection when examining a common source epoch. Use the same four curves with equal weights for that diagnostic, and never choose a stopping rule or a subset of draws from their external losses.
- Before comparing quantitative filters, reconstruct all ordered roles and coverage counts for every tissue. Validate the full replay grid and retain failed learning checks. Distinguish missing checkpoints from empty strata. Report exposure, held-out skill, Z and signed as well as absolute gaps, then compare supervision and filters. Match supervision within each arm for interactions and keep unconditional results alongside the matched subset.
- In quantitative stopping checks compare the four source curves of each architecture and output on the two primary filters. Reconcile histories with the original selected and final replays first. Retain the independent selection as primary and report the common epoch as a history-based sensitivity analysis. Use the fixed final epoch for equal-update comparisons between architectures.
- Require the full prespecified paired refit ledger before reporting sign frequencies for S68 slots 20–39. Verify both studies against the ordered role digests, including multiplicities. Only family and 7/25 are shared. Do not equate the quantitative objectives and budget with those of binary NT transfer.
- Before submitting a chain of cluster jobs, verify each generated script against the full commit in its intended worktree. Check the literal revision guard as well as shell syntax. If a submission fails before training, check receipts and downstream cancellations first and replace only missing work.
- Check the magnitude and uncertainty of small positive skill estimates. For the quantitative pilot, resample entire target components on validation, test and ZSV using the same weights across all forecasts. Report conditional pointwise ranges alongside the original gates. Refit variability, assay variability and independent confirmation require separate analyses.
- Separate the squared mean offset and centered error in quantitative transfer. Restore the original fitted model and verify its predictions before adding support examples. Use the same disjoint target component draws for every predictor. Label target-calibrated errors as few-shot transfer and keep the original no-target-label comparison, source selection reuse and both constant references visible.
- For S68 sign stability verify all 20 slots before reporting outcomes. Keep validation, test and external skill per output, failed models, coverage, QC and ties. Separate matching across filters from matching across supervision modes. For the latter, count a four-fit interaction once. Follow the same refit across stopping rules and retain signed gaps as well as magnitudes. No tail intervals or summation of related tissues as independent trials.
- In composition-matched exposure checks identify relatives under 7/25 first. Match whole target components within roles on GC and CpG before opening labels. Reuse pairs across filters, models and stopping rules. Record unmatched queries and coverage loss. Keep external loss, validation and test gaps, full-output learning gates and QC alongside the within-pair differences. These are exploratory policy effects on previously inspected queries.
- Before inferring pretraining exposure from a split BED, replay the public loader's actual input spans, edge handling and shifts. For Caduceus-PH use eight 131,072-base tiles per start. Retain the literal BED sensitivity and distinguish any overlap from full containment in one input. Coordinate access alone cannot establish training membership or label leakage.
- Distinguish the published NT-v2 collection, versioned dataset splits and actual pretraining batches. Recompute file membership from the generator's slices. Treat mouse mm10 and GRCm39 as separate builds and verify the full oriented window after coordinate conversion. Keep unmatched windows in denominators. A reference match alone leaves optimizer exposure unknown.
- Before PH adaptation compare frozen features and trainable gradients at both starts, keeping bidirectional projections tied. Check a full two-strand batch on the scheduled GPU. Separate numerical smoke tests from learning results, discard synthetic updates and record any accelerator restriction for the pinned scan library.
- Do not assume the same seed creates bit-identical random PH weights on different CPU nodes. Use the fixed safetensors archive from the reference CPU check, verify the restored state digest and retain the original seeded initialization as an explicit diagnostic only.
- Require matching CPU and GPU PH preflights and a verified random archive before PH supervision. Share the NT training loop and audit identical assignments, batch orders, head starts and checkpoint budgets. Distinguish the 256 informative PH coordinates from the 512 nominal readout inputs. Report the individual tissue gates and keep each comparison conditional on its target and training mode.
- Treat reciprocal intergenic alignments as a separate task. Keep candidate selection independent of labels. Check both directions, orientation, full input boundaries and distances to transcript bodies. Count overlap groups and shared parent chains separately. Do not equate window counts, alignment chains and independent gene families.

For #1626, run the two stages in README and the intergenic history tests before using regions. Keep each reciprocal pair and its entire retained component in a single role. Count invalid bases, direct contacts, transitive exclusions and coarse ancestry sensitivity separately. Rebuild on the maximum context including augmentation for shared splits. Never infer independence from these four inventories or compare performance across different retained populations as a context effect.

For #1627, verify both species and chromosome keys after decoding the binary inventory in intergenic_folds. Require the archive join regression test. The pilot without decoded historical coordinates is invalid. Report joint reachability separately from the packing upper bound and never count individual queries in overlapping native contexts as independent.

For #1628, inspect only library chromosome inventories until intergenic eligibility is frozen. Verify both full-length reciprocal mappings and oriented bases in both assemblies. Propagate non-identical and missing placements across projected overlaps and original groups, independently per width. Separate previously used donors from new loci.

For #1629, replay historical contacts per pair on a common eligible panel before any mask sensitivity. Preserve coordinate bans, group links and the strict all-word exclusion for actual use. Distinguish mask provenance, word complexity, inventory frequency and exact extension. Keep regions and species explicit and avoid inferring shortcut learning or homology from a word hit.

For #1632, distinguish which pairs form links from which pairs contribute to reported component sizes. Keep the same measured denominator across graph sensitivities and label the strict cohort separately. Retain all historical links for the primary strict check. Never interpret two-way packing capacity as the number of independent test observations.

For #1633, freeze the 65 whole reserve groups before inspecting visible alignments. Keep both species and all linked pairs together. Verify the four coordinate systems and canonical words at the boundary. Keep the reserve outside native grouping, audit both target limits, and distinguish direct, transitive and giant-group coverage from evidence of supervised leakage.

For #1636, check all five role vectors against the archived assignment ledger. In S68 distinguish identical queries across policies within one draw from resampled queries across draws. Do not isolate a training-only effect from these draws or silently change their resampling scheme.

For #1637, convert slot to an integer for verify_series while preserving the original TSV representation for exact tag checks. Test both representations before replaying an archived series.

For S68 use learning_attrition.py on the frozen 20 draws for role-specific failures. Keep both filter and supervision axes and retain every failed comparison in the denominator. The external gate is a retrospective description only. Never match new models, tune or select checkpoints on ZSV. Track evaluation resampling across draws separately from within-draw query equality.

For the fixed-query control (#1640), retain the preflight and reject changed ordered queries, multiplicities of exposed relatives or minibatch order. Cross the model initial seed with training composition, keeping the permutation seed fixed. Use slot zero as the unresampled reference. Keep full, signed and absolute external gaps plus training and validation controls per output. Never overwrite the earlier 20 refits.

For #1643, merge native group IDs in one namespace across both assemblies. Count aligned pairs once. Keep the 65 reserve groups outside the graph. Use the exact attainable smaller side and report the assumption that no visible pairs are removed.

For #1639 keep the liver reserve sealed. Read benchmarks/dna_leakage/INTERGENIC_PROTOCOL.md. Report failures of role capacity, control isolation and power before inspecting any assay responses. Do not search salts or select on missed alignments. Keep training access to ordinary queries separate from forbidden links among controls.

For #1645 exercise the full intergenic allocation export. Keep the chain ID distinct from order_chain and verify ordered positions independently for both transfer directions.

For #1641 require matching ordered role vectors, full histories, training and prediction file hashes before comparing per-output numerical drift. Distinguish same-node replay from cross-node differences. A changed selected epoch or learning flag is substantive even if the first numerical deviation is small.

For #1647 check the preidentified human family CTCF replay on its own node. Retain all eight outputs and both checkpoint rules. No selecting epochs with target losses. Do not infer cross-hardware equivalence from a same-node match.

For #1648 verify saved states on the fitting node, both starts, assignment digests, denominators, whole training curves and all 24 fit receipts before aggregating. Preserve each tissue. Count each filter by mode interaction once. Do not mix the orthrus-1 diagnostic with the kraken series.

For #1649 read RODENT_PRIMATE.md in benchmarks/dna_leakage before using the GSE159815 pilot. Keep the metadata audit separate from response data. Exclude pooled candidates and optimal IDR files, preserve animal-level uncertainty, and require a separate historical contact and capacity screen before any assay access.

For #1646 keep the locked rn6 to rheMac8 direction and the chain table order. Use full reciprocal 300-base blocks on autosomes 1 through 20 with a 5 kb annotation buffer. Count each pair once, joining overlapping windows or equal parent IDs in the matching namespace. Keep the sequence screen and coordinate history checks separate.

For #1650 treat multiple SRR accessions of the same experiment as one sample. Reconcile both accession sources and both read mates. Record the mean bases per paired spot without assuming equal mate lengths. Do not equate public raw spot counts with usable coverage.

For #1651 verify the assembly MD5s and the full historical archive. Include old intergenic candidates in the history. Join canonical 41-base contacts on both strands, propagate through parent chains and physical overlaps before exclusions, and keep ambiguous components in attrition counts. No reserve or new training until the coordinate gate is resolved.

For #1652 use every aligned block for projected contacts, including one-base fragments. Keep the original minimum width for panel discovery. Treat conflicts, missing placements and direct historical contacts as exclusions across the full connected group. Never publish coordinate counts as independent families. The 239-group lower bound is necessary for this allocation and cannot establish power.

For #1653 join both historical graphs over the full ordered panel before applying exclusions. Do not select the row-wise intersection. Report losses by identity band and retain overlapping reasons. Check all 31 role combinations, including the 550-window chain-exclusion arm. No reserve, hashFrag comparison or outcomes until the separate eligibility checks pass.

For #1654 keep all queries and training counts fixed. Only external=clean supplies a valid ZSV. Retain the deliberately invalid controls in separate tables. Never condition the diagnostic comparisons on passing a post-treatment gate. Count complete independent panels, not positions, roles, tasks or models.

For #1655 keep the original learning decision unchanged. Report the post hoc sensitivity to shared and position-wise training frequencies for random labels. A reduction in variance in a marginal estimator cannot demonstrate input-dependent prediction. Never treat the exact simulated marginal as an available real-world reference.

For #1657 retain the legacy binary history reader. At the projection boundary decode both assembly and chromosome keys before looking up text chain targets. Check all 95,566 historical intervals and test a one-base overlap through the gzip reader.

For #1659 use only the already scored paired ledger. Freeze ordering and multiplicity, verify archived losses and nulls, preserve the two original ordinary-role gates and separate stages. Report the cost of variation and benefit of correspondence on the full and hashFrag-defined subsets. No row-wise permutation significance or reclassification of the historical gates.

For #1664 resolve the observed table relative to the contrasts receipt within each quantitative slot. Always validate both its digest and 2,560 rows before restricting to full outputs.

For #1665 keep the rat to macaque cohort closed to outcomes. Attribute attrition to coordinate history, ambiguity and propagation across groups without weakening the locked exclusion. Upper bounds based on individual windows do not certify independence.

For #1666 verify both the publication receipt and score checksum before deciding whether a failed job needs a replay. On transient ENOTEMPTY after unlink, retry only the final removal of the exact staging directory with bounded delays. Never ignore a persistent failure or change the exclusive publication rules.

For #1668 count a quartet once, align by draw and tissue and compare supervision modes only after both filter contrasts qualify. Keep signed gaps and ordinary losses. Preserve draw multiplicity and empty denominators in resampling diagnostics. Never call resampling the existing draws independent confirmation.

For #1669 compare the same binary observations under the two filters. Separate squared mean error and net contribution of variation. Reconstruct both signed gaps before interpreting absolute changes. An improved Brier score need not imply improved ranking or identify why external examples were easier.

For #1671 count animal groups from documented relationships. Verify both specimen and parent records. Keep reported age and date-derived age separate. PRJEB14330 contains one related donor group per species for the liver ATAC comparison and cannot establish independent donor replication.

For #1672 use species-specific autosome sets and check both chain directions. Keep the 239-group minimum, label-free historical isolation and donor validation separate. A failed donor cohort can never be rescued by large genome-level counts.

For #1675 carry the same donor and related group across PRJEB14330 and PRJNA665194. Never use a new BioSample identifier alone to infer donor independence or the same donor name to claim byte-identical sequencing files.

For #1674 require all six projections against 95,566 earlier records and express secondary hits in primary coordinates. A single aligned base can cause a historical contact. Keep prior rat/macaque candidates separate from this inventory. Stop below 239 groups without inspecting labels.

For #1676 retain all 20 existing NT-v2 draws. Verify original class counts, probabilities, ordinary and external roles. Use equal class weights and the symmetric signed-gap decomposition only for retrospective analysis. Keep the S110 eligibility rules independent of these outcomes.

For #1677 preserve the archived protocol fields and the conflicting publication separately. The six PRJDB38345 specimens come from a sibling-paired intervention. Keep them out of the independent livestock donor comparison.

For #1679 restrict the retrospective audit to existing evaluation roles. Retain every original group even if a draw gives it zero weight. Distinguish MGI links in the panel from the expanded graph and from genome-wide family size. Never choose new external examples using their measured activity.

For #1680 reconstruct all original components before attributing the archived history flag. Separate contacts of the target row, its paired locus and the rest of the component. Distinguish exposure in a specific training split from earlier design history. The external historical flag is unavailable.

For #1681 give all three evaluation roles the same distribution of input strata within a draw. Keep the two filters and every readout paired. Sum weights within original groups before computing effective sizes. Do not select by weighted results or describe this as correction for unobserved history.

For #1682 restrict all three target roles to one paired sampling frame. Each rotation is a fresh fit. Exclude all holdout groups before similarity grouping. Never pass previously fitted weights between rotations. Keep this internal holdout separate from untouched external validation.

For #1683 rebuild the six visible search spaces separately from the verified rotation. Exclude both hidden roles and all their expanded groups before BLAST. Require complete unsaturated search and agreement with native grouping. Reuse the pre-filter source priority within each rotation.

For #1684 train all three rotations from scratch. Verify the invariant family training order, selected epochs and predictions. Signed family gaps cancel algebraically across a complete cycle. This is a pipeline check. Compare individual absolute gaps and same-query changes separately. Do not select by internal holdout scores.

For #1685 prefer one Slurm array element per rotation and source when six serial searches could exceed a wall limit. Never duplicate a live search. Validate each checkpoint before reuse and reconstruct all training assignments before publishing the joint result.

For #1686 count the optimistic maximum after ignoring projection uncertainty only as an upper bound. Never use these counts to re-admit a group, reserve a panel or open activity tracks.

For #1687 compare source skill scales only after reproducing the original null for every binary arm. Hold the learning checks fixed, exclude ZSV from selection and keep chromosome calibration separate from independent replication. Aggregate per-output errors for the macro null.

For #1688 keep all three source scales and their intersection. Match filters and supervision modes separately on the same scale. Apply S110 own-mean checks for tissue readouts only. Neither external loss nor the direction of change can determine eligibility. Count each quartet once.

For #1689 require the same 261-column model and exact GC and CpG reconstruction. Do not truncate inputs or retune training after masking. Use identical rotation assignments and a distinct results directory. A gain under role rotation on old groups is an internal control only.

For #1690 keep the six matched 512-column rotation grids separate from the 261-column pilot and the 440-update encoder study. Verify complete feature fingerprints and subject order before fitting. Compare per-output source selection and common epoch 50. Keep single and joint modes distinct. The internal holdout cannot affect eligibility.

For #1691 count one interaction per quartet, keep filter matching distinct from supervision matching, and require a common rotation and initialization for each comparison. Check leakage metrics only after eligibility is fixed. Keep signed differences alongside absolute gaps and counts across the two seeds. Do not treat rotations as six new independent cohorts.

For #1692 fix one epoch across both pilot architectures using the eight source validation curves within a direction, assay, initialization type and tuning regime. Keep the four-curve and individual stops separate. Use aggregate histories only at the shared stops. Verify assignments and exclude external scores from every gate.

For #1694 bootstrap the original target groups in each role independently. Share each draw across all paired model variants and all tissues. Keep checkpoints and training fixed. Do not select by intervals or treat a conditional resample as independent replication.

For #1695 choose one source epoch within each architecture for both initialization types. A minimum shared across architectures but chosen separately for random and pretrained weights cannot support a same-epoch initialization comparison. Keep the forecast regression descriptive and separate from any supervised prediction.

For #1696 never start a second active PH training job. The only contingency is a scheduler dependency on failure with an explicit TIMEOUT check for the original human source. Keep all completed receipts and stop on incomplete writes. A successful primary job cancels the fallback branch.

For #1697 keep the 281 matched triples intact across roles and resamples. Use 20 new training-priority draws, two fixed head starts and both stops. Keep all six target assignments unchanged. This post hoc tissue was identified on the original rotations. Do not treat repeats on these groups as a new confirmation.

For #1699 use the full fit for training-priority repeats. The bootstrap shortcut suppresses epoch 50. Check predictions at both stops immediately for each fit, even if source validation selected the last epoch. Job 27407 produced no valid result.

For #1698 pin all three filter checksums and the complete 28-library panel before training. Check full inputs, assignment order and count strata in all 480 role-by-track cells. Retain zero counts for level. Report missing shapes and QC flags without choosing cohorts or filters by target coverage.

For #1700 fit 12 separate jobs on one CPU type using the verified #1698 report. Every slot starts 12 fresh fits. Cross both initializations with a single minibatch schedule. Never treat equal family inputs across rotations as independent fits for inference. Save all histories and check the same source epochs and predictions for family assignments across the three rotations before summarizing.

For #1701 replay selected and final quantitative predictions from weights. Check all 20 recorded epochs against fixed role denominators. For family fits hash the ordered inputs, source roles and forecasts without the rotating target role labels. The historical pass_skill flag includes holdout outcomes. Use learned for eligibility here, based only on training, source validation, ordinary validation and test.

For #1702 verify all family forecasts across rotations and match source skill without the internal holdout. Within each tissue and endpoint keep individual, last, four-model common and eight-model common epochs separate. Count one interaction per quartet. Use the eight-model stop for direct architecture comparisons and report composition-only results as interim.

For #1703 compute fixed-query eligibility with fixed_eligibility.py from the verified #1648 observations before counting improvements. The original full_output_matched and all_matched include external success. Report those as historical checks only. Test that changing only external outcomes cannot change eligibility. Restrict the cross-node diagnostic to its own output directory.

For #1704 keep the historical S96 denominator as a diagnostic only. Use refit_eligibility.py for the main three-stop filter denominator and the one-per-quartet supervision analysis. Separate a reduction in sensitivity from preserved ZSV under both policies. Do not mix tissue-specific two-stop NT outputs with three-stop assay means.

For #1705 keep the two starting states paired by training draw. Draw zero is the original reference. Exclude it from every training resample distribution. Report sign reversals relative to the reference and between starts separately, excluding ties from reversals. Count interactions once per quartet. Different metric rows repeat eligibility and gain flags, so count those from one metric only. Keep the two seeds descriptive.

For #1706 audit all 20 paired training resamples before fitting. Protect every group shared by any two original training pools or present in any nontraining role in either direction, including originally omitted copies. Preserve their exact positions. Match full count histograms including zero copies, retaining hashFrag support. Reuse unchanged fits and keep this sensitivity analysis separate from #1640. Do not select by evaluation performance.

For #1707 depend on the corresponding completed original draw, verify its fit receipts, and train only changed allocations. Reconstruct the forecasts of changed and reused models from their weights. Recompute the common epoch for each new quartet, including the two reused members where applicable. Compare only with the same draw, seed, endpoint and checkpoint rule. Do not treat this sensitivity analysis as a second independent sample.

For #1709 use fixed_query_intervals.py only with the original kraken reference allocation and verified #1648 and #1703 records. Pair query-component weights across both policies, modes and starts. Reproduce the S75 intervals for seed 15520. The stronger learning diagnostic checks both ordinary roles for both fits, without conditioning on ZSV. Report individual and final epochs separately. These intervals condition on the trained fits and are pointwise across outputs.

For #1710 keep forecasts unchanged. Verify the raw MSE and signed gaps against #1648 for both starts and reproduce the raw #1617 decomposition for 15520. Separate squared bias, squared difference in standard deviations and the remaining covariance term. Only signed gaps are additive. Do not equate the covariance term with a rank metric or treat these descriptives as causal evidence.

For #1711 compare both filters at every common epoch and at their own source minima. Use pilot_stopping.py with the verified #1692 cross report. Decompose the selected contrast into the equal-epoch contrast and two within-filter changes, retaining the sign of each. Never optimize the anchor on target data. Count all 20 epochs as one trajectory. Only selected and final epochs have verified tissue predictions.

For #1712 freeze PH on midas and cross pretrained and three random encoders with three initial readouts. Reuse the eight original fits per direction. Keep the 15520 batch schedule in every comparison. Verify all six new and original head and random encoder hashes across directions. Compare the same head across encoders, count the pretrained fit once per head and condition, keep the S68 cohort descriptive. Use source validation for stopping, check each tissue on ordinary validation and test, and retain ZSV only as an outcome.

For #1714 match the ordered 281-window cohort across all three historical target roles using the #1698 fingerprints. Check coverage including empty profiles and compare family forecasts on the same cohort at every epoch. Keep individual, last and common 12-fit source epochs separate. Report the full distribution before diagnostics of learning and matched source skill. A cohort becomes ordinary in another rotation, so these checks cannot certify independent validation. Only unweighted signed gaps preserve their sum under reindexing. A role switch changes hashFrag training data and does not isolate a causal effect of relatives.

For #1715 recover missing tissue scores at the two shared source stops by replaying the frozen #1712 heads. Check the original ordered batches, encoder and readout hashes, all epoch histories, both saved prediction arrays and the archived tissue reports before using intermediate scores. Cache only exact input batches within a frozen encoder. Use source validation for both common epochs and report the same epoch for every tissue. Never count replayed heads as new evidence.

For #1716 keep the same target-group bootstrap weights across all PH heads, encoders, filters, modes and both archived stops. Recompute absolute gaps for each fit before averaging. A pretrained head contributes once per condition. Verify the eight original filter contrasts per direction against #1694. Report signed changes between stops using paired draws and separate learning and source matching from the full-grid estimates. These pointwise intervals condition on the fits and exclude new training groups.

For #1717 keep internal curve indices zero-based and all exported epoch labels one-based. For an eight-model comparison require both selected records to report the same epoch as the four-member rows at the across stop. The original 27444 output is retained only to check the metadata correction.

For #1719 use the same 1,999 component draws as #1709 across all ten training resamples, both multiplicity designs, both starts and both archived stops. Require exact agreement with every original point estimate. Keep the two designs separate, reuse only identical predictions, and never count repeated checkpoints as new evidence. Report whether both filters beat the nulls on validation and test alongside the pointwise intervals.

For #1720 lock the 44 allocations to #1640. Fit only draws 1 through 10, never refit the reference. Reuse the frozen pretrained PH weights and the first two readout starts of #1712 with batch order 15520. Report source-selected, common, 19 and 20 separately for each tissue. Check learning against internal nulls and match source skill without consulting ZSV. These are repeated training samples on historical groups.

For #1721 verify both RNA and ATAC links to the same liver specimen using the assay-specific ENA identifiers. Keep negative intervals and the reported dates unchanged. Chronology conflicts preclude age-matched confirmation until independently resolved. No assay values enter this check.

For #1722 use identical ordered query groups and 5,000 paired draws per role across all frozen PH training resamples. Recompute the mean-prediction constant inside each bootstrap draw. Check the original point estimates for both stops and both filters. These post hoc intervals condition on the trained fits and do not adjust for the grid search.

For #1723 allow integer-valued float strings for PH training counts and reject fractional, missing, nonfinite or out-of-range values before normalizing by 550. Validate against the stored null on each role.

For #1724 count the E-MTAB-15542 biological unit by cross-linked individual, preserving all technical groups. Keep all libraries and runs from one donor together. The snATAC study is a separate candidate, with no confirmed transfer or relationship to bulk cohorts. Require exact assembly and historical-overlap checks before any use of measurements.

For #1726 use Ensembl Compara 113's archive for the two exact assemblies. Its README identifies the data as release 106 with dog as reference. Verify the archive and each MAF digest. Never count blocks or tiled lengths as independent units. Both reciprocal mapping and full-context exclusion remain open before using labels.

For #1727 separate standalone snATAC from Multiome, spatial and RNA-only studies. Compare declared individual labels across nonhuman liver SDRFs after stripping surrounding whitespace and checking species and sex. Do not infer independence from a label mismatch. Use study-level counts only for human samples. Group shared animals across assays before any split.

For #1728 keep both Ensembl 113 top-level genomes intact, including non-autosomal contigs. Check published checksum receipts, SHA256, sequence lengths, annotation accessions, every feature bound and every MAF axis before reverse mapping. Any mismatch requires investigation before selecting windows.

For #1730 use an independent cat-query placement against the full dog genome with minimap2 2.31, asm20 and one reference index. Retain secondary and inverted records. Validate every PAF interval and CIGAR against #1728 before joining to the dog-reference net. Missing or ambiguous alignments do not establish absence of homology. Keep measurements sealed.

For #1731 use one centered 300 bp window per canonical span. Treat 2,048 and 8,192 bp as separate diagnostics. Verify both forward-genome sequences, exclude transcript bodies with 5 kb flanks on either side, and reject any additional reported MAF or PAF contact on either axis. Require continuous basewise reprojection by a primary alignment. Report sequential counts within identity bands. Keep positions on CTLab. Do not equate agreement with family independence or unseal assay values.

For #1733 localize every NCBI FCS report interval using its exact GenBank sequence accession and length. Keep unlocalized scaffolds distinct from their associated chromosomes. Do not select any flagged axis as a model input. Keep all contigs as competitors when checking alignment ambiguity. A report without rows gives no guarantee of purity.

For #1736 use genomic_align_block.group_id from Ensembl Compara 113 MLSS 1985. Join every block by the MAF header ID and verify both aligned lengths. Reject missing or duplicated records. Mark entire groups with inconsistent axes, orientation, overlap or order unresolved. Keep the parent ledger on CTLab. A count of chains is an upper bound on groups remaining after merging contacts.

For #1737 match the four GenBank assemblies to their versioned RefSeq counterparts in the reports. Join mammal names by accession before reading positions in each public NT list. Distinguish missing accessions, listed relatives, public validation and the unknown training history of the checkpoint. Do not infer independence from a missing accession.

For #1738 use every reciprocal 300 bp pair, keep unresolved parents in the graph and exclude their entire components at each step. Join positive-length overlaps on either axis, Compara parents, shared primary PAF records and exact strand-independent 41-mers in that order. Build components across all identity bands before summarizing. A PAF record supplies an extra link, never a certified parent. Report zero eligible groups explicitly. Do not select by hashFrag errors or open profiles.

For #1730 independently decompress the complete PAF with checks/recount_reverse.sh before joining the windows. Compare the compressed SHA-256 with the manifest and verify the full type-by-strand table including zero cells. Do not equate opposite orientation with an inversion tag. Count alignments separately from windows and families.

For #1731 run checks/check_windows.py --server with assertions enabled in the run directory before exporting counts. Compare both position ledgers with their digests and reproduce every cell. Report each reverse retention fraction relative to forward-unique windows in that band. The original 300 bp screen retained zero pairs below 70% identity. Do not rank splitters for that stratum or treat a missing alignment as an unrelated negative.

For #1736 compare the independent parent receipt against the ledger digest, summary digest, number of blocks, parents and inconsistent parents. Count all window widths in the receipt. Before stratifying, check whether parents in the middle identity band are already represented in the upper band.

For #1739 apply the reserve and role fractions to the full group inventory only. Bound the number of lower-identity parents in a role by the smaller of the role size and the total lower-identity count. Do not equate the latter with groups affected by a splitter.

For #1738 keep the dog and cat intergenic panel closed. The 112 final groups leave 89 visible and nine each for calibration and stopping. Do not spend resources on a historical map for this failed comparison. Reassess coverage separately for a different cohort. Recount group membership on the server before quoting the result.

For #1740 use the frozen release 113 dog, cat and pig protein tables. Keep the sheep assembly mismatch out. Join all relations among the twelve species before excluding previous components. Match high-confidence one-to-one gene pairs by both protein identifiers and homology ID in both directions. Report historical genes missing from the graph. The count outside the eight panels is provisional. No assay, promoter or pretraining clearance follows from a protein graph.

Correction to #1740 under #1741. A single row per relation in these Compara TSVs cannot establish reciprocal reporting. Preserve the original failure as a diagnostic only. Use both SQL members as specified in LIVESTOCK.md, never mirror an export row, and compare the results with the independent graph traversal. Do not equate agreement between formats with independent evidence for orthology.
