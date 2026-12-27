# Does the memory setup work, and why did sub-00161 fail?
gh run download 51974209114 -n meld_sub-00161 -D out
grep -aniE "error|killed|abort|exited|terminated|signal" out/fs_outputs/sub-00161/scripts/*.log | grep -v "radial error\|distance error\|without error" | tail -30
bash tools/meld/swap.sh
