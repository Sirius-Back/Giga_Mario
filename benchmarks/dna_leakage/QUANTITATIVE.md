# Reciprocal quantitative panel · analysis plan (#1548)

Frozen before fitting any quantitative target, after inspecting file metadata and the
first CTCF lung library totals. This reuses the 9,076 inspected promoters. It is
an exploratory transfer study. No independent-family or pretraining claim follows.

## 1. Exposure

Use the expanded 0.11 graph, protect source selection and external groups, and
reconstruct roles before optimization with tissue_rebuild.roles and allocate.
Verify both strands and full 300-base coordinates. Keep the 0.12 arms, ordered
indices and target roles paired across models. HashFrag 7/25 is the primary
reference. Keep 7/60, unfiltered and fixed-order GC-matched family controls.
An exposed query and a change due to access to a relative are distinct outcomes.
Report known relatives separately in validation and test. Repeated copies of
one component in a bootstrap draw share its multiplicity in all arms.

## 2. Tasks and measurement

Use the exact 16 peak experiments and 28 released alignments in profile_inputs.tsv.
Retain inherited quality flags by tissue and species. For example, the stomach ATAC tracks for human and
mouse differ in their recorded signal quality.
Species and tissue effects can be confounded by age, library protocol and depth.
Keep the full panel, tabulate flagged tracks separately, and do not claim matched
donors across assays. Check every replicate pair within a track for agreement in
log rate and shape. A single replicate has no empirical replicate agreement.

For library r use the BAM index count M_r of mapped alignments before additional
filters. For each promoter and strand-resolved bin b let c_rb be unshifted aligned
5-prime ends passing the stored filter. Both mapped ends may count for paired ATAC.
Compute u_b as the mean over replicates of 1,000,000 c_rb / M_r. This denominator
does not adjust for the retained fraction after filtering, input background,
sequence bias, fragment length, or assay efficiency. Report totals, covered-window
fractions and forward/reverse balance per library. A read may contribute to more
than one overlapping window. No denominator is estimated from scored windows.

- Level is log1p(sum_b u_b), with zero-end examples retained. Evaluate MSE and
  Spearman across promoters per tissue. Compare with the training mean and a
  composition baseline. Standardization for optimization uses training data only.
- Shape is u_b / sum_b u_b on 30 consecutive 10-base bins and two strand channels
  in promoter orientation. The primary metric is Jensen-Shannon divergence in nats
  per nonempty promoter, equally weighted. Also report raw-end strata 1–9, 10–19
  and at least 20 for sensitivity, plus each denominator and empty fraction. Zero
  signal supplies no shape. Compare with a mean training profile and a uniform
  distribution. Only the shape component is masked for an empty observation.
  If a role has no usable shape observations, report unavailable. Do not select
  tracks, checkpoints or filters by this mask's observed performance.

## 3. Architecture and learning

Use a compact BPNet-style predictor as a prototype. Distinguish it from a native
BPNet or ChromBPNet reproduction. The common-input experiment uses 300 bases,
identical source roles, no sequence shifts, identical minibatch order and seeds,
and equally many updates. Compare four tissues per assay with both assays jointly.
Select checkpoints only on source validation, separately for level and shape,
and retain last-epoch scores. Define level success by improvement over the training
mean plus positive rank correlation on validation, test and external roles. Shape
must beat both nulls on those roles. Require improvement over the corresponding
training-derived baseline on training and selection roles as well. Report failed
and undefined checks for each tissue, and the unfiltered estimates. A matched
readout contrast also requires source-selection skill 1 - loss/null to differ by
at most 0.05 in each arm. Use the training-profile mean for the shape denominator.
Matched subsets condition on performance and are sensitivity analyses only.

## 4. Safeguards

For each loss report external Z, signed G = Z minus ordinary validation loss and
absolute G before averaging, with a second gap against test. Compare family against
7/25 by the paired differences in Z and absolute G. Start with ATAC mouse to human
and CTCF human to mouse. Retain the reverse directions. Use paired family refits
for uncertainty. Keep allocation orders, initializations, tissues and biological
replicates distinct. Never treat repeated predictions as independent families.

### Reference query intervals (#1709)

Use the original query components and 1,999 paired draws of S75. Check both starts for each primary direction, mode, tissue and endpoint. Archived forecasts cover source-selected and final epochs. Other epochs require separate replay. For shape, compare each draw with the better of the uniform and mean training profiles. For level use the training mean. Report whether both filters beat the baselines with positive pointwise lower limits on both ordinary roles. Keep this flag separate from the existing source match. The effect subtracts family exclusion from hashFrag 7/25 for loss, signed gaps and absolute gaps. A positive external loss difference favours family exclusion.

```bash
python benchmarks/dna_leakage/fixed_query_intervals.py \
  --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" \
  --targets "$T/targets" --folder "$W/kraken1641_0" --replay "$W/draw1648_0" \
  --gate "$W/eligible1703_0" --history "$T/conditional" --out "$W/interval1709"
```

### Signed gap components (#1710)

Use all 256 reference level outputs, including reverse transfers. Keep both starting states and individual and final epochs separate. For raw predictions p and observations y the squared loss equals squared mean error plus the squared difference between population standard deviations plus twice the difference between their product and the covariance. This expression also handles constant predictions. For each component subtract the ordinary value from its ZSV value. Compute absolute gaps only after summing the signed contributions. No target fitting or correction is involved.

```bash
python benchmarks/dna_leakage/fixed_level_components.py \
  --root "$D" --mapping "$P/paths/groups.tsv" --reference "$R/heads_nt_random" \
  --targets "$T/targets" --folder "$W/kraken1641_0" --replay "$W/draw1648_0" \
  --history "$T/level_cal" --out "$W/components1710"
```
