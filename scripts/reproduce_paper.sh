#!/usr/bin/env bash
# The full protocol of Section 5 on one dataset. Expect many GPU-hours per seed at the paper's
# defaults; see docs/reproducibility.md for the cost of each stage and how to scale it down.
#
#   bash scripts/reproduce_paper.sh amazon-beauty cuda
set -euo pipefail
DATASET=${1:-amazon-beauty}
DEVICE=${2:-cuda}
OUT=runs/paper/${DATASET}

bastion-bench prepare --dataset "${DATASET}" --output "splits/${DATASET}"

# 1) Train once with the paper's menu costs, then measure the menu on this machine.
bastion-bench train --splits "splits/${DATASET}" --device "${DEVICE}" --seed 2021 \
    --output "${OUT}/calibration"
bastion-bench measure-costs --splits "splits/${DATASET}" --device "${DEVICE}" \
    --run "${OUT}/calibration" --output "${OUT}/menu.json"

# 2) Five seeds with the measured menu; as in the paper, the mean-latency budget is the mean
#    latency of TIGER with beam width 20 on the same machine.
BUDGET=$(python -c "import json; print(json.load(open('${OUT}/menu.json'))['tiger_b20_mean_ms'])")
bastion-bench benchmark --splits "splits/${DATASET}" --device "${DEVICE}" \
    --menu "${OUT}/menu.json" --budget-ms "${BUDGET}" --seeds 2021 2022 2023 2024 2025 \
    --ablations no-level-verifier no-terminal-verifier no-voting vote-identifier \
                vote-pool-rerank truncated-pool exact-projection \
    --flops 200 --retention 2000 --bootstrap 10000 --output "${OUT}"

# 3) Accuracy-versus-latency frontier (Table 9 / Figure 2) on the first seed.
bastion-bench frontier --splits "splits/${DATASET}" --device "${DEVICE}" \
    --menu "${OUT}/menu.json" --run "${OUT}/seed-2021" --output "${OUT}/frontier"
