#!/usr/bin/env bash
# In-container entry of the final 12-point A/B on one HF Jobs H200 (public.ecr.aws/whitecircle/halo:hopper-1.3.0).
# Checks every staged file against SHA256SUMS, unpacks base 2ffbfc15 and head 022ab9d8 and exits 3 unless each
# unpacked tree commits to its expected git tree, records the environment, then runs final_matrix.py. Records sync to
# the output bucket every 5 minutes and once more at the end. Arguments: driver seconds, child seconds.
set -uo pipefail
STAGE=/stage
TREES=/tmp/halo-trees
WORK=/tmp/halo-out
DRIVER_SECONDS="$1"
CHILD_SECONDS="$2"
declare -A EXPECTED=([base]=c8902ef40a424621106854588ef99676e122ba70 [head]=5989d8b25070ed120897e99495d0377db2bd89ed)

mkdir -p "$WORK" /tmp/hf /tmp/halo-data
(cd "$STAGE" && sha256sum --check --strict SHA256SUMS) || exit 3
for side in base head; do
    tree="$TREES/$side"
    mkdir -p "$tree" && tar -xzf "$STAGE/$side.tar.gz" -C "$tree" || exit 3
    git -C "$tree" init -q -b main && git -C "$tree" add -A --force &&
        git -C "$tree" -c user.name=snapshot -c user.email=snapshot@localhost commit -q -m snapshot || exit 3
    actual="$(git -C "$tree" rev-parse 'HEAD^{tree}')"
    [ "$actual" = "${EXPECTED[$side]}" ] || { echo "tree of $side is $actual, not ${EXPECTED[$side]}"; exit 3; }
    echo "$side tree $actual verified"
done | tee "$WORK/trees.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || exit 3

run="$(date -u +%Y%m%dT%H%M%SZ)-final-12"
dest="/out/$run"
mkdir -p "$dest" || exit 4
echo "records sync to $dest"
{
    date -u +%Y-%m-%dT%H:%M:%SZ
    nvidia-smi
    python -c 'import sys, torch, transformers; print(sys.version); print("torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__, "device", torch.cuda.get_device_name(0))'
    df -h /tmp
    free -g
    nproc
} > "$WORK/preflight.txt" 2>&1
cat "$WORK/preflight.txt"

(while sleep 300; do cp -ru "$WORK/." "$dest/" 2>/dev/null; done) &
syncer=$!
cd "$TREES/head"
HF_HOME=/tmp/hf HALO_DATA_ROOT=/tmp/halo-data PYTHONUNBUFFERED=1 python "$STAGE/final_matrix.py" \
    --base-tree "$TREES/base" --head-tree "$TREES/head" --script "$STAGE/run.sh" --root /tmp/halo-data/ref \
    --out "$WORK/final-12" --driver-seconds "$DRIVER_SECONDS" --child-seconds "$CHILD_SECONDS" 2>&1 |
    tee "$WORK/driver.log"
code=${PIPESTATUS[0]}
kill "$syncer" 2>/dev/null
wait "$syncer" 2>/dev/null
cp -r "$WORK/." "$dest/" || exit 4
cmp "$WORK/final-12/final.json" "$dest/final-12/final.json" || exit 5
sha256sum "$dest/final-12/final.json"
echo "driver exit $code; records in $dest"
exit "$code"
