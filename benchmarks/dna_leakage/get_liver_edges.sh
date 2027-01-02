#!/bin/bash
set -euo pipefail
export LC_ALL=C
export PATH="$HOME/miniconda3/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
base=https://ftp.ensembl.org/pub/release-113
file=Compara.113.protein_default.homologies.tsv
test -e genome_db.txt.gz || curl --max-time 60 -fsSL "$base/mysql/ensembl_compara_113/genome_db.txt.gz" -o genome_db.txt.gz
echo '41aed97381eaef71afa86c9c53d08efc5df63630dfafe1b28d216ab0ac4f0642  genome_db.txt.gz'|sha256sum -c -
gzip -dc genome_db.txt.gz > genome_db.txt
while read -r sp assembly checksum blocks; do
    date -Is
    echo "$sp $assembly"
    test "$(awk -F '\t' -v sp="$sp" '$3==sp {print $4}' genome_db.txt)" = "$assembly"
    url="$base/tsv/ensembl-compara/homologies/$sp"
    curl -fsSL --max-time 90 --retry 2 "$url/CHECKSUMS" -o "$sp.check"
    test "$(awk -v file="$file" '$3==file {print $1,$2}' "$sp.check")" = "$checksum $blocks"
    if test ! -f "$sp.tsv"; then
        curl -fsSL --max-time 3200 --retry 2 -C - "$url/$file" -o "$sp.tsv.part"
        test "$(sum -r "$sp.tsv.part" |awk '{print $1,$2}')" = "$checksum $blocks"
        mv -n "$sp.tsv.part" "$sp.tsv"
    fi
    test "$(sum -r "$sp.tsv" |awk '{print $1,$2}')" = "$checksum $blocks"
    sha256sum "$sp.tsv"
done <<'SPECIES'
canis_lupus_familiaris ROS_Cfam_1.0 16129 571073
felis_catus Felis_catus_9.0 19382 484873
sus_scrofa Sscrofa11.1 21607 727930
SPECIES
sha256sum genome_db.txt.gz *.tsv > inputs.sha256
date -Is
