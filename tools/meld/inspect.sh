# How much memory does mris_sample_parc need? Uses the surfaces from the first test run.
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL
bash tools/meld/swap.sh
docker pull -q meldproject/meld_graph:v2.2.7
gh run download 51924232216 -n meld_sub-00058 -D out
mkdir -p "$RUNNER_TEMP/lic" in; printf '%s\n' "$FS" > "$RUNNER_TEMP/lic/license.txt"
f=$(awk '$1=="sub-00058"{print $2}' tools/meld/scans.tsv); curl -sf -o in/t1.nii.gz "https://s3.amazonaws.com/openneuro.org/$f"
cat > in/go.sh <<'X'
source $FREESURFER_HOME/FreeSurferEnv.sh >/dev/null
$FASTSURFER_HOME/run_fastsurfer.sh --seg_only --sd /seg --sid s --t1 /in/t1.nii.gz --batch 1 --py python3.9 > /seg.log 2>&1
export SUBJECTS_DIR=/out/fs_outputs; S=sub-00058
ls /seg/s/mri; cp "/seg/s/mri/aparc.DKTatlas+aseg.deep.mgz" "$SUBJECTS_DIR/$S/mri/aparc.DKTatlas+aseg.orig.mgz"
one() {
  mris_sample_parc -ct $FREESURFER_HOME/average/colortable_desikan_killiany.txt -file $FASTSURFER_HOME/recon_surf/$1.DKTatlaslookup.txt -projmm 0.6 $2 -surf white.preaparc $S $1 aparc.DKTatlas+aseg.orig.mgz test$3.annot > /tmp/l.txt 2>&1 &
  p=$!; m=0; t=0
  while kill -0 $p 2>/dev/null; do
    v=$(awk '/VmRSS|VmSwap/{s+=$2}END{print int(s/1024)}' /proc/$p/status 2>/dev/null); [ "${v:-0}" -gt $m ] && m=$v
    [ $((t%15)) = 0 ] && echo "$1 $2 t=$t MB=$v"; sleep 1; t=$((t+1)); [ $t -gt 420 ] && kill -9 $p
  done
  wait $p; echo "RESULT $1 opts=[$2] exit=$? seconds=$t peakMB=$m"; tail -3 /tmp/l.txt
}
one rh "-f 5" A
one lh "-f 5" A
X
# cap the container's RAM so that it swaps instead of starving the machine
( while sleep 20; do free -m | awk '/Mem|Swap/{printf "%s used=%s free=%s  ",$1,$3,$4}END{print ""}'; grep -H . /sys/block/zram0/mm_stat 2>/dev/null; done ) &
docker run --rm --memory 12g --memory-swap -1 -v "$PWD/out:/out" -v "$PWD/in:/in" -v "$RUNNER_TEMP/lic:/lic:ro" -e FS_LICENSE=/lic/license.txt --entrypoint bash meldproject/meld_graph:v2.2.7 /in/go.sh
