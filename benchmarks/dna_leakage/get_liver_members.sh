#!/bin/bash
# Fetch one table at a time. Keep partial files for resumption, never expand whole dumps.
set -euo pipefail
export LC_ALL=C
url=https://ftp.ensembl.org/pub/release-113/mysql/ensembl_compara_113
curl -fsSL --max-time 120 --retry 2 "$url/CHECKSUMS" -o CHECKSUMS
while read -r name s blocks; do
    f="$name.txt.gz"
    date -Is
    echo "$f"
    test "$(awk -v k="$f" '$3==k {print $1,$2}' CHECKSUMS)" = "$s $blocks"
    if test ! -f "$f"; then
        curl -fsSL -C - --connect-timeout 60 --speed-time 300 --speed-limit 32768 --retry 3 "$url/$f" -o "$f.part"
        test "$(sum -r "$f.part" | awk '{print $1,$2}')" = "$s $blocks"
        mv -n "$f.part" "$f"
    else
        test "$(sum -r "$f" | awk '{print $1,$2}')" = "$s $blocks"
    fi
    sha256sum "$f" | tee "$f.sha256"
done <<'TABLES'
species_set 27267 113
gene_member 60844 235114
seq_member 33356 327310
homology 62538 4693054
homology_member 13950 36367141
TABLES
cat *.txt.gz.sha256 > verified.sha256
date -Is
