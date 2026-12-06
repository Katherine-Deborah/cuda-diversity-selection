#!/bin/bash
# bundle for slurm/fullscale.sbatch (full-scale pipeline timing, about 250 MB). On CARC:
#   scp full_bundle.tgz <netid>@discovery.usc.edu:~ ; mkdir -p ~/ee451-diverse && cd ~/ee451-diverse && tar xzf ../full_bundle.tgz && sed -i 's/\r$//' slurm/*.sbatch && mkdir -p slurm/logs
tar czf full_bundle.tgz slurm/fullscale.sbatch src/fullscale_prep.py src/fullscale_hf_tok.py src/fullscale_feat.py src/normalize.py src/features.py \
  cpipe/wordpiece.cpp cpipe/vocab/vocab.txt cpipe/vocab/uni.txt cpipe/vocab/tokenizer_config.json cpipe/vocab/special_tokens_map.json \
  cembed/minilm2.cu cembed/minilm_weights.bin cembed/baseline_torch.py cembed/hf_minilm/config.json cembed/hf_minilm/model.safetensors \
  bench_local/kcenter_cuda_v2.cu bench_local/kcenter_cpu_opt.cpp data3/train.jsonl
ls -la full_bundle.tgz
