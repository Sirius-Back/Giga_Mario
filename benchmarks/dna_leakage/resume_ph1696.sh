#!/bin/bash
# Submit from the original Caduceus checkout as an array containing only index 1.
set -euo pipefail
export PATH="$HOME/miniconda3/bin:$PATH"
W=../benchmark_runs/20261229_v14
test "${SLURM_ARRAY_TASK_ID:?}" = 1
test "$(sacct -nX -P -j 26994_1 -o State)" = TIMEOUT
test "$(sacct -nX -P -j 26994_0 -o State)" = COMPLETED
test "$(git rev-parse HEAD)" = 49445b08c47c3e5e37bb339bb2556539d075fe54
echo "2a670f74532ad627ff5ce993aadffed0b9c332502c29c43a48fe8deeec9a96ce  $W/cad1623.sh" | sha256sum -c -
test -f "$W/cad1623/transfer_mouse/manifest.json"
test ! -e "$W/cad1623/audit"
folder="$W/cad1623/transfer_human"
if test -f "$folder/manifest.json"; then
    echo "Allocation already closed. Leave all checks to the audit."
    exit 0
fi
test ! -e "$folder/scores.tsv"
for cell in "$folder"/*/; do
    if ! test -f "$cell/manifest.json"; then
        echo "Incomplete output directory $cell. Inspect before recovery." >&2
        exit 1
    fi
done
# The original loop validates every existing cell before skipping it.
exec bash "$W/cad1623.sh"
