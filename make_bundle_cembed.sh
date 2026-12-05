#!/bin/bash
# ~110 MB bundle for slurm/cembed.sbatch (A40 test of the CUDA MiniLM forward pass).
# 1) scp cembed_bundle.tgz <netid>@discovery.usc.edu:~
# 2) on CARC: cd ~/ee451-diverse && tar xzf ../cembed_bundle.tgz && sed -i 's/\r$//' slurm/cembed.sbatch && mkdir -p slurm/logs cembed/out && sbatch slurm/cembed.sbatch
tar czf cembed_bundle.tgz cembed/minilm.cu cembed/compare.py cembed/minilm_weights.bin cembed/data/P.tok cembed/data/A.tok cembed/data/B.tok cembed/data/golden_4000.npz src/normalize.py src/features.py src/kcenter.py slurm/cembed.sbatch
ls -la cembed_bundle.tgz
