#!/bin/bash
# bundle for slurm/profile_train.sbatch and slurm/nodrop.sbatch (needs data3/ and the earlier select bundle already on CARC)
# 1) scp rm_bundle.tgz <netid>@discovery.usc.edu:~   2) cd ~/ee451-diverse && tar xzf ../rm_bundle.tgz && sed -i 's/\r$//' slurm/*.sbatch && mkdir -p slurm/logs
tar czf rm_bundle.tgz src/reward.py src/exp_select.py src/profile_train.py data_prof/train2k.jsonl data_prof/val1k.jsonl slurm/profile_train.sbatch slurm/nodrop.sbatch slurm/fast.sbatch tests/test_bucket.py
ls -la rm_bundle.tgz
