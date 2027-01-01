#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
file=reverse1730/cat_to_dog.paf.gz
test -s reverse1730/manifest.json
test ! -e reverse1730.tsv
sha256sum "$file" > reverse1730.sha256
gzip -dc "$file" | LC_ALL=C awk -F '\t' 'BEGIN {OFS="\t"} {
  k=""; for(i=13;i<=NF;i++) if($i~/^tp:A:/) k=substr($i,6)
  if(k!~/^[PSIi]$/ || $5!~/^[+-]$/ || $3<0 || $4>$2 || $8<0 || $9>$7) exit 3
  n[k OFS $5]++
} END {for(k in n) print k,n[k]}' | sort > reverse1730.tsv.part
mv -n reverse1730.tsv.part reverse1730.tsv
cat reverse1730.tsv
