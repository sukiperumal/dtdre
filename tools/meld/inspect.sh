# Prints parts of a stage 1 artifact, because artifacts cannot be opened from the analysis machine.
gh run download 51924232216 -n meld_sub-00058 -D out
cd out && find . -path '*sub-00058/scripts/*' | xargs ls -la
S=$(find . -type d -path '*sub-00058/scripts')
for f in "$S"/*.log; do echo "=== $f"; tail -n 60 "$f" | cut -c1-400; done
grep -rniE 'error|killed|not found|no such' "$S"/*.log | cut -c1-300 | tail -30
