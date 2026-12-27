# Why did FLAIRpial fail for sub-00120?
gh run download 51974209114 -n meld_sub-00120 -D out
d=out/fs_outputs/sub-00120/scripts; ls -la $d
grep -niE "error|killed|abort|exited|not found|cannot" $d/recon-all.log | tail -40
echo ----; tail -n 70 $d/recon-all.log
