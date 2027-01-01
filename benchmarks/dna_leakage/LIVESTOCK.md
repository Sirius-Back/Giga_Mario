# Liver ATAC candidate in cattle and pig

## Biological units before any measurements

The [comparative ATAC study](https://doi.org/10.1186/s12864-020-07078-9) used ARS-UCD1.2 and Sscrofa11.1. The source is [PRJEB14330](https://www.ebi.ac.uk/ena/browser/view/PRJEB14330). We screened metadata only. The [companion paper](https://doi.org/10.1038/s41467-021-22100-8) identifies the animals in Fig. 1 and describes their relationship and age in the methods.

| Animal | Liver specimen | Parent record | Published age | Date difference | Relatedness within species |
|---|---|---|---|---|---|
| M08 | [SAMEA4454667](https://www.ebi.ac.uk/ena/browser/view/SAMEA4454667) | [SAMEA4454765](https://www.ebi.ac.uk/ena/browser/view/SAMEA4454765) | 14 months | 809 days | Same sire |
| M22 | [SAMEA4455415](https://www.ebi.ac.uk/ena/browser/view/SAMEA4455415) | [SAMEA4455463](https://www.ebi.ac.uk/ena/browser/view/SAMEA4455463) | 14 months | 805 days | Same sire |
| P348 | [SAMEA4454612](https://www.ebi.ac.uk/ena/browser/view/SAMEA4454612) | [SAMEA4454604](https://www.ebi.ac.uk/ena/browser/view/SAMEA4454604) | 6 months | 170 days | Littermates |
| P350 | [SAMEA4454578](https://www.ebi.ac.uk/ena/browser/view/SAMEA4454578) | [SAMEA4454592](https://www.ebi.ac.uk/ena/browser/view/SAMEA4454592) | 6 months | 170 days | Littermates |

Each animal contributes one experiment with two paired-end runs. The eight runs yield four specimens but only one related donor group per species. The male animals are recorded as adults. The cattle specimens report 14 months, consistent with the paper. Dates in the specimen and parent records imply about 26 months. Flag a discrepancy above one month to allow rounding. Do not repair dates by inference, infer equivalent development between species, or treat reported read counts as effective depth. This series cannot supply independent donor replication. Keep measurements sealed. Genome-level coordinate feasibility is a separate question.

## Reproduction

Save this [ENA run query](https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJEB14330&result=read_run&fields=run_accession,study_accession,sample_accession,secondary_sample_accession,experiment_accession,scientific_name,sample_alias,library_name,experiment_alias,library_strategy,library_source,library_selection,library_layout,instrument_model,read_count,base_count&format=tsv&limit=0) as PRJEB14330_alias.tsv. Save the eight [ENA XML records](https://www.ebi.ac.uk/ena/browser/api/xml/SAMEA4454667) using the corresponding accession as the filename and .xml as suffix. Run `python benchmarks/dna_leakage/livestock_metadata.py INPUT_DIR DONORS.tsv`. Confirm inventory, links in both directions, donor ages, run layout and the two age warnings. The pedigree information is transcribed from the paper and cannot be inferred from distinct identifiers.

## Genome-level capacity before tracks

The first genomic direction is cattle to pig. We screen [bosTau9](https://hgdownload.soe.ucsc.edu/goldenPath/bosTau9/liftOver/) chromosomes 1–29 versus [susScr11](https://hgdownload.soe.ucsc.edu/goldenPath/susScr11/liftOver/) chromosomes 1–18. Use reciprocal over.chain.gz alignments and each assembly's database/ncbiRefSeq.txt.gz saved as ASSEMBLY.refseq.gz. Hashes in livestock_intervals.py pin the two annotations and both chains. Run `python benchmarks/dna_leakage/livestock_intervals.py --sources INPUT_DIR --out NEW_DIR`.

The central 300 bases of each gap-free forward block must map uniquely over the full width in both directions and return to the identical oriented interval. Keep a 5 kb buffer around transcripts in each species. Join overlapping inputs and shared parent chains in either assembly, with separate namespaces. This bounds coordinate capacity for other possible donors as well. Fewer than 239 groups stops this design. If more remain, project the complete inventory against hg38, mm10 and mm39 from both assemblies, propagate contacts and uncertain placements across groups and repeat the threshold check. No candidate can establish independence from the coordinate count. Do not fetch individual measurements, reserve roles or run hashFrag from this screen.

## Cross-study donor exclusion

The [second study](https://www.ebi.ac.uk/ena/browser/view/PRJNA665194) contains [M08](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4799621), [M22](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4799622), [P348](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4799623) and [P350](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4799624). Preserve all run identifiers. Assign both submissions to the same animal using project, laboratory, species, organ, animal label and cross-checked accessions. For donor holdout, exclude the entire within-species pedigree group of that animal from development. New identifiers add zero independent animals. Whether the underlying reads are identical remains untested.

Query ENA read_run for `tax_tree(9913) AND library_strategy="ATAC-seq"` and the same query for 9823. Export run_accession, study_accession, sample_accession, experiment_accession, sample_alias and sample_title to bovine_atac.tsv and pig_atac.tsv. Use all records in both queries and run `python benchmarks/dna_leakage/livestock_aliases.py INPUT_DIR CROSSWALK.tsv`. The two-study crosswalk is specific to these entries. Use a separate provenance review for other accessions.

## Coordinate contact with pre-existing panels

The 31,850 input pairs belong to 404 chain groups before projecting to prior assemblies. Run `python benchmarks/dna_leakage/livestock_projection.py --sources UCSC_DIR --intervals INTERVALS_DIR --archive HISTORY.tsv.gz --out NEW_DIR`. The six over.chain.gz files are pinned in livestock_projection.py. The archive contains 95,566 previously inventoried intervals in hg38, mm10 and mm39.

Use both species' reference assemblies for projection. Express pig hits in the cattle orientation, including single-base fragments. For each historical assembly require at least one full placement, agreement of all aligned pieces and at most one parent chain per direction. Propagate historical contacts, ambiguous and incomplete placements across the union of original groups and overlapping projections. Count the remaining groups before attempting any subsequent sampling. Stop below 239. Passing this screen alone cannot certify independence from previous rat/macaque candidates, sequence similarity, pretraining or related animals.

## Related male pig samples and a protocol discrepancy

The [methods and data statement](https://doi.org/10.3390/biom14040427) connect six liver ATAC libraries to PRJCA022591. The [archive](https://www.ebi.ac.uk/ena/browser/view/PRJDB38345) uses PRJDB38345, DRP015351 and CRA014278. Each experiment links to a BioSample with the matching NGDC project, tissue, age of 180 days and sex. The experiment titles and specimen records agree on labels. The animal study used three sibling pairs with one animal per pair assigned to castration. The other animals were intact. Treat C and I as different conditions. The article does not establish that each numeric suffix is an independently verified pedigree key.

| Label | Experiment | NGDC experiment | Specimen | NGDC specimen | Protocol field |
|---|---|---|---|---|---|
| C1 | [DRX786363](https://www.ebi.ac.uk/ena/browser/view/DRX786363) | CRX915605 | SAMD01740195 | SAMC3300517 | Tn5 |
| C2 | [DRX786364](https://www.ebi.ac.uk/ena/browser/view/DRX786364) | CRX915606 | SAMD01740196 | SAMC3300518 | Tn6 |
| C3 | [DRX786365](https://www.ebi.ac.uk/ena/browser/view/DRX786365) | CRX915607 | SAMD01740197 | SAMC3300519 | Tn7 |
| I1 | [DRX786366](https://www.ebi.ac.uk/ena/browser/view/DRX786366) | CRX915608 | SAMD01740198 | SAMC3300520 | Tn8 |
| I2 | [DRX786367](https://www.ebi.ac.uk/ena/browser/view/DRX786367) | CRX915609 | SAMD01740199 | SAMC3300521 | Tn9 |
| I3 | [DRX786368](https://www.ebi.ac.uk/ena/browser/view/DRX786368) | CRX915610 | SAMD01740200 | SAMC3300522 | Tn10 |

The publication describes Tn5 across all six libraries. Five LIBRARY_CONSTRUCTION_PROTOCOL fields disagree with this account. Preserve both records, avoid interpreting the number sequence as confirmed experimental batches and exclude this series from the independent adult donor comparison. No assay values were needed for this decision.

## Cross-assay date check in PRJEB14330

For both cattle liver specimens the reported RNA library preparation precedes specimen collection by 220 days. The two RNA experiments [ERX1534654](https://www.ebi.ac.uk/ena/browser/api/xml/ERX1534654) and [ERX1534655](https://www.ebi.ac.uk/ena/browser/api/xml/ERX1534655) use ERS1460829 and ERS1460830. These records link to the same BioSamples as ATAC experiments [ERX3937059](https://www.ebi.ac.uk/ena/browser/api/xml/ERX3937059) and [ERX3937067](https://www.ebi.ac.uk/ena/browser/api/xml/ERX3937067) through SRS3906986 and SRS3906987. The ATAC libraries were prepared 466 days after the stated collection. This conflict prevents using the collection field to establish the age at sampling. Neither assay establishes a replacement date.

Save the ENA XML for the two cattle liver specimens and parents above, the two ERS records, the four experiments and runs ERR1464177, ERR1464178 and ERR3929459 through ERR3929462 as ACCESSION.xml in one directory. Run `python benchmarks/dna_leakage/livestock_chronology.py INPUT_DIR DATES.tsv`. The two ERS records supply the collection date, while the BioSamples supply age and units. The six runs give four experiments on two animals in one paternal family.

## Separate single-nucleus liver candidate

[BioStudies E-MTAB-15542](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-15542) and [ENA PRJEB97111](https://www.ebi.ac.uk/ena/browser/view/PRJEB97111) describe ten adult individuals. Keep this single-nucleus assay separate from bulk liver. The four dogs and two cats, two pigs and two sheep represent ten donor labels. Kinship and identity across studies remain unverified. In particular, keep the two libraries of CAT_F1 together, and likewise both libraries of PIG_M1. Only one individual of each sex appears in each of the three smaller species.

Download the [study JSON](https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-15542) as E-MTAB-15542.json and the original IDF and SDRF files. Save the [ENA run inventory](https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJEB97111&result=read_run&fields=run_accession,study_accession,sample_accession,experiment_accession,sample_alias,sample_title,scientific_name,experiment_title,tissue_type,library_strategy,library_layout&format=tsv&limit=0) as PRJEB97111.tsv. Save the ENA XML for PRJEB97111 and each BioSample as ACCESSION.xml. Run `python benchmarks/dna_leakage/liver_donors.py INPUT_DIR DONORS.tsv`. Confirm 324 file entries, 108 runs, 12 library labels and ten technical replicate groups. The SDRF spells the assay identifier for SA215 in lower case. Match this token case-insensitively only after requiring an unambiguous link to both the source and processed file. Keep measurements sealed until the exact four assemblies, reciprocal mapping, full-context independence and donor overlap have been checked.

## Cross-assay overlap in the liver atlas

Use the [Kaessmann liver resource](https://apps.kaessmannlab.org/liver_app/) for context and the [BioStudies study API](https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-15542) for the frozen roster. Save study JSON as E-MTAB-N.json for N = 15509 and 15538 through 15553. Download the original E-MTAB-N.sdrf.txt for 15509, 15538–15540, 15542–15544, 15546–15550 and, separately, [12180](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-12180). Run `python benchmarks/dna_leakage/liver_atlas.py INPUT_DIR REPORT.tsv`. The external mouse study stays outside the 17-study roster.

Match nonhuman liver donors by species, the individual field after trimming surrounding whitespace, and sex. Collapse the western lowland gorilla subspecies to species level. The human ATAC sample count comes only from the study summary. Keep Multiome separate. A missing match gives no assurance of independence. Flag conflicts on the same species and individual even when sex differs. In particular, both feline bulk RNA labels conflict with single-nucleus metadata. Exclude feline bulk from paired use and prevent splitting potentially shared donors across roles. Matching animal labels across separate assays does not pair individual cells.

## Coordinate checks in dog and cat

Use the dog-reference [Compara archive](https://ftp.ensembl.org/pub/release-113/maf/ensembl-compara/pairwise_alignments/clfa_ros_cfam_1.0.v.fcat_felis_catus_9.0.lastz_net.tar.gz) from release 113. Its README identifies the original alignment as release 106. Run `canine_map.py ARCHIVE SCAN`. Count autosomal spans without gaps and separately require canonical bases on both sides. A MAF block is not an independent family.

Use the two [release 113 top-level FASTA files](https://ftp.ensembl.org/pub/release-113/fasta/) and corresponding [GTF files](https://ftp.ensembl.org/pub/release-113/gtf/) in REFS/canis_lupus_familiaris and REFS/felis_catus. Keep the two columns from each published CHECKSUMS record in FILENAME.check, verify with BSD sum, and save sha256sum output in FILENAME.sha256. Run `canine_references.py REFS SCAN AXES`, then `canine_reverse.py MINIMAP2 REFS AXES OUT` using the pinned executable. Place cat queries on the dog assembly to check the map from the cat side. Retain competing hits and alignments on non-autosomal contigs. The [minimap2 documentation](https://github.com/lh3/minimap2/blob/master/cookbook.md#cross-species-full-genome-alignment) describes limited sensitivity at high divergence. This diagnostic can preferentially retain conserved segments. Compare inclusion by similarity stratum before drawing conclusions about remote homology. No assay values enter either step.

For a second count, name OUT reverse1730 and submit `sbatch /path/to/checks/recount_reverse.sh` from its parent directory after the mapper exits successfully. Use a fresh run directory. Match reverse1730.sha256 to the compressed file digest in the manifest. Sort the headerless reverse1730.tsv and the body of reverse1730/scores.tsv in the same locale and require exact equality. Each row gives the type tag, strand and number of records. A missing combination means zero. The initial reference run gave 234,513 records, including 234,115 P, 324 S, 73 I and one i. Keep the 398 non-P records for ambiguity screening. These are counts of reported placements before the window filters.

Run `canine_windows.py direct ARCHIVE REFS AXES DIRECT` and then `canine_windows.py reverse AXES DIRECT OUT PAIRED`, where OUT is the completed cat-query mapping. Keep positions.tsv on the server. Count one centered 300 bp window in each uninterrupted canonical span. Leave odd surplus on the right in forward dog coordinates. Repeat separately for 2,048 and 8,192 bp. Compare aligned matches within each window in bands below 70%, 70% to below 80%, and at least 80%.

Require both forward sequences to match the references. Exclude transcript spans plus 5,000 bp on both sides, then any additional MAF interval overlapping either window even partially. Among survivors record any cat-query contact, then full ungapped projection onto the same dog coordinates and strand, then unique primary agreement. Reject additional PAF overlaps on either genome, including secondary and inverted placements. Uniqueness is conditional on the records reported by both aligners. Neither MAF records nor individual windows define independent groups.

## Assembly quality before selection

Use the [NCBI assembly and FCS reports](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/policies-annotation/genomeftp/) from the GenBank directories for GCA_000181335.4 (Felis_catus_9.0), GCA_014441545.1 (ROS_Cfam_1.0), GCA_000003025.6 (Sscrofa11.1) and GCA_002742125.1 (Oar_rambouillet_v1.0). Store both as ACCESSION_assembly_report.txt and ACCESSION_fcs_report.txt. Run `assembly_screen.py REPORTS AXES/scores.tsv SCREEN.tsv`. An unlocalized scaffold assigned to a chromosome has its own coordinates. Retain all placements for ambiguity checks, including those on flagged scaffolds. Restrict model inputs to assembled autosomes. Recheck if the assembly, scope or reports change. An empty screen means only that this report lists no intervals.

## Parent chains in Compara

The [MAF exporter](https://github.com/Ensembl/ensembl-compara/blob/release/106/scripts/dumps/DumpMultiAlign.pl#L1016-L1023) emits the alignment block ID. The [net writer](https://github.com/Ensembl/ensembl-compara/blob/release/106/modules/Bio/EnsEMBL/Compara/RunnableDB/PairAligner/AlignmentProcessing.pm#L428-L441) retains the group ID of the input chain. These are separate fields in the [Compara schema](https://static.ensembl.org/info/docs/api/compara/compara_schema.html#genomic_align_block). Check the release-specific pair and keys before using the field.

Run `bash /path/to/get_compara_chains.sh` from an empty SOURCE directory to check the published sums, record hashes and extract the Clfa-Fcat LastZ comparison from [release 113](https://ftp.ensembl.org/pub/release-113/mysql/ensembl_compara_113/). Run `canine_chains.py ARCHIVE SOURCE AXES DIRECT OUT --paired PAIRED`. Omit the optional argument only for a one-way audit. The SQL rows must match all 2,231,328 MAF block IDs and both aligned lengths exactly. Check collinearity in oriented coordinates across the entire parent, including rows outside the candidate windows. Flag the full parent if any block conflicts. Match each emitted window to its original position, strand, width and number of matches before counting parents. Report the union across similarity bands separately since a chain may contribute to several bands. Unresolved windows remain in attrition totals and supply no eligible parent. Neither counts of chains nor counts of blocks certify independent families.

## NT-v2 pretraining inventory

Run `nt_mammals.py NT_FOLDER REPORTS COUNTS.tsv`. Use the four assembly reports above. In NT_FOLDER place urls.txt and multi_species_genomes.py from [the release snapshot](https://huggingface.co/datasets/InstaDeepAI/multi_species_genomes/tree/2f4b74ca1e83e18c8c6e18f208c709b746c98b1d) with the prefix release_, plus the two files and original_urls.csv from [the updated snapshot](https://huggingface.co/datasets/InstaDeepAI/multi_species_genomes/tree/b7326579fa3528b5896f5f4aa1554ad69ad5f105) without a prefix. All nine inputs have pinned hashes. The inventory includes every mammalian entry in the original paths even if it is missing from one snapshot. The cohort rows use the paired RefSeq identifier from each GenBank report. Public validation membership alone cannot establish that an optimizer saw the assembly or that related sequences were absent during training.

## Component counts before historical exclusions

Run `canine_groups.py AXES REFS BACK PAIRED PARENTS RECOUNT OUT`. BACK contains the verified PAF and PARENTS contains the chain join. RECOUNT is the independent JSON receipt from the secondary MAF reconstruction with the parent ledger and score digests and 48 checked cells. The graph starts with all reciprocal 300 bp pairs including unresolved parents. Add links cumulatively for overlapping intervals on either genome, the same Compara parent, the same primary cat-query alignment record, and any shared canonical 41-mer from either genome. A PAF record is a conservative grouping feature, not a reconstruction of a second parent chain. Exclude an entire component when any member has an inconsistent parent. Form groups before taking identity strata. A component may occur in multiple strata. Keep the coordinate ledger on CTLab.

Use 239 groups as the necessary design floor before reserve allocation under the earlier fractions. Report 34 low-identity groups as a separate planning diagnostic. This does not count affected groups or establish power. Historical contacts, related donors and pretraining remain separate checks.

To generate RECOUNT from a run directory containing chain1736/blocks.tsv, geometry1726/ with the Compara archive, paired1731 and parents1736, copy the files from `checks/chain1736/` into the run's chain1736 directory. The cluster job uses SLURM_SUBMIT_DIR as the run directory and Python from the local Miniconda installation. Submit `sbatch --cpus-per-task=3 --mem=4G chain1736/recount.sh` from the run directory after the parent join. The verifier parses the original MAF column by column, recovers centers in forward coordinates on both axes, checks the order and strand of every parent, and checks all counts against both ledgers. The resulting receipt is chain1736/recount.json.

## Recounting the positional screen

Use Python 3.11 or newer with assertions enabled. From the directory containing axes1728, scan1726, reverse1730, direct1731 and paired1731, run `python /path/to/checks/check_windows.py --server`. This reads both position ledgers, reconstructs the ordered filters and checks all stratified counts. To check a copy of the summaries alone, place the script beside the five directories and omit `--server`. The summary check cannot verify individual positions.

For the initial 300 bp screen the reverse step retained 0/43, 356/3,364 and 50,058/81,009 forward-unique pairs in ascending identity bands. Only one 2,048 bp pair and no 8,192 bp pairs survived. Keep the 300 bp screen separate from any future alternative mapping design. It cannot evaluate recovery of relatives below 70% identity.

The release 113 join at 88531ca matched 2,231,328 blocks to 79,291 coherent parent chains. The independent reconstruction reported 258,453 windows across the three widths and 48 cells. For the pooled 300 bp analysis the successive parent counts were 2,996, 531, 292 and 119. All 74 parents in the reciprocal middle band also occur in the highest band. Verify the complete receipt before using these counts.

Run checks/forward_ceiling.py on parents1736/scores.tsv. Already after transcript exclusion the 52 pairs below 70% identity occupied only 30 chains. The 43 forward-unique pairs occupied 21, including 18 pairs in one chain. That ceiling is below 34 even if every pair could be mapped back and every chain were affected. Do not rerun this cohort with a different mapper to claim confirmation of the lower-band effect.
