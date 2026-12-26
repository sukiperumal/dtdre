#!/bin/bash
# Memory for mris_sample_parc, which needs about 28 GB per hemisphere, nearly all of it zeros.
# Compressed RAM (zram) holds that easily; a swap file is the fallback.
sudo swapoff -a
sudo modprobe zram 2>/dev/null || { sudo apt-get -qq update; sudo apt-get -qq install -y "linux-modules-extra-$(uname -r)" >/dev/null; sudo modprobe zram; }
if [ -e /sys/block/zram0/disksize ]; then
  echo lz4 | sudo tee /sys/block/zram0/comp_algorithm >/dev/null || true
  echo 100G | sudo tee /sys/block/zram0/disksize >/dev/null
  sudo mkswap -q /dev/zram0 && sudo swapon -p 100 /dev/zram0
fi
sudo fallocate -l 30G /swapfile2 && sudo chmod 600 /swapfile2 && sudo mkswap -q /swapfile2 && sudo swapon -p 1 /swapfile2
sudo sysctl -qw vm.page-cluster=0
swapon --show; free -g
