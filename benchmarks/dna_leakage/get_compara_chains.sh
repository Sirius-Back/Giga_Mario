#!/bin/bash
set -euo pipefail
export LC_ALL=C
url=https://ftp.ensembl.org/pub/release-113/mysql/ensembl_compara_113
date -Is
curl --fail -sSL --max-time 90 "$url/CHECKSUMS" -o CHECKSUMS
for name in ensembl_compara_113.sql.gz method_link_species_set.txt.gz genomic_align_block.txt.gz;do
  test ! -e "$name"
  case "$name" in
      ensembl_compara_113.sql.gz) published='56515 6';;
      method_link_species_set.txt.gz) published='30246 180';;
      genomic_align_block.txt.gz) published='63376 2728180';;
  esac
  test "$(awk -v k="$name" '$3==k {print $1,$2}' CHECKSUMS)" = "$published"
  curl --fail -sSL --max-time 6900 --retry 1 -C - "$url/$name" -o "$name.part"
  test "$(sum "$name.part" | awk '{print $1,$2}')" = "$published"
  mv -n "$name.part" "$name"
  sha256sum "$name" | tee -a checks.sha256
  date -Is
done
gzip -dc method_link_species_set.txt.gz | awk -F '\t' '$1==1985 {if($2!=16 || $4!="Clfa-Fcat LastZ (on Clfa)")exit 4;print;n++}END{if(n!=1)exit 5}' > mlss.tsv
gzip -dc genomic_align_block.txt.gz | awk -F '\t' '$2=="1985" {if(NF!=8)exit 6;print;n++}END{print n > "count.txt";if(!n)exit 7}' > blocks.tsv.part
mv -n blocks.tsv.part blocks.tsv
sha256sum blocks.tsv |tee -a checks.sha256
cat count.txt
head -3 blocks.tsv
date -Is
