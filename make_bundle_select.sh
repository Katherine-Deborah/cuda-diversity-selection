#!/bin/bash
# ~80 MB code+data bundle for slurm/select.sbatch (the k-center order is built on CARC by slurm/order.sbatch).
# 1) scp select_bundle.tgz data3/emb_minilm_train.npz <netid>@discovery.usc.edu:~    (embeddings 667 MB, separate)
# 2) on CARC: cd ee451-diverse && tar xzf ../select_bundle.tgz && mv ../emb_minilm_train.npz data3/ && bash slurm/submit_select.sh
tar czf select_bundle.tgz src/exp_select.py src/reward.py src/normalize.py src/features.py src/kcenter.py slurm/select.sbatch slurm/order.sbatch slurm/submit_select.sh data3/train.jsonl data3/val.jsonl data3/test.jsonl data3/train_ids.json
ls -la select_bundle.tgz
