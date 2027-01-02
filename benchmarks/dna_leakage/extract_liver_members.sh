#!/bin/bash
# Run in the directory containing the verified release 113 table dumps.
set -euo pipefail
export LC_ALL=C
test ! -e selected.sha256
test "$(wc -l < verified.sha256)" = 5
if command -v pigz >/dev/null 2>&1; then
    decompress=(pigz -dc -p 2)
else
    decompress=(gzip -dc)
fi
sha256sum -c verified.sha256
extract() {
    local table="$1" program="$2"
    local target="$table.selected.tsv"
    test ! -e "$target"
    date -Is
    "${decompress[@]}" "$table.txt.gz" | awk -F '\t' -v OFS='\t' "$program" > "$target.part"
    test -s "$target.part"
    mv -T "$target.part" "$target"
    wc -l "$target"
}
extract gene_member '$6==211 || $6==240 || $6==473 {print $1,$2,$6,$7}'
extract seq_member '$6==211 || $6==240 || $6==473 {print $1,$2,$4,$6,$8}'
extract homology '($2==105103 || $2==147139 || $2==147757) && $3=="ortholog_one2one" && $15=="1" {print $1,$2,$3,$15}'
# Examine membership of every high-confidence one-to-one call, not just those in the TSV export.
extract homology_member 'BEGIN {while ((getline line < "homology.selected.tsv")>0) keep[substr(line,1,index(line,"\t")-1)]=1}
    (substr($0,1,index($0,"\t")-1) in keep) {print $1,$2,$3}'
sha256sum gene_member.selected.tsv seq_member.selected.tsv homology.selected.tsv homology_member.selected.tsv > selected.sha256
date -Is
