#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
test ! -e chain1736/recount.json
cd chain1736
sha256sum -c verify1736.sha256
g++ -std=c++17 -Wall -Wextra -O3 verify1736.cpp -o verify1736
cd ..
a=geometry1726/clfa_ros_cfam_1.0.v.fcat_felis_catus_9.0.lastz_net.tar.gz
echo "1cfa58b7dffb0c32aebd0f380a3184fa3676f28a6ff3cb0576e01a6f4aa2c4dd  $a" |sha256sum -c -
tar -xOzf "$a" --wildcards '*/clfa_*.maf' |chain1736/verify1736 chain1736/blocks.tsv | "$HOME/miniconda3/bin/python" chain1736/verify1736.py > chain1736/recount.json.part
mv -n chain1736/recount.json.part chain1736/recount.json
cat chain1736/recount.json
