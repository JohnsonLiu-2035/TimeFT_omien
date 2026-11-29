#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=${TIMEFT_PYTHON:-python}
out=results/lr_schedule/fullrank_cross_dataset
mkdir -p "$out/logs"
"$python" -c 'import torch; assert torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 3090"'
for dataset in ETTh1 ETTh2 ETTm2; do
    trial="$out/formal/$dataset"
    reference="$trial/timeft/config.json"
    if [[ "$dataset" == ETTh1 ]]; then
        reference=results/lr_schedule/formal/ETTh1/timeft/config.json
    else
        "$python" -u -m reproduction.table5.train --dataset "$dataset" --variant timeft \
            --data-dir dataset --lradj cosine --seed 2021 --output "$out" 2>&1 | tee "$out/logs/$dataset-timeft.log"
    fi
    "$python" -u -m reproduction.lr_schedule.fullrank_cross_dataset geometry --dataset "$dataset"
    "$python" -u -m reproduction.table5.train --dataset "$dataset" --variant timeft_fullrank \
        --data-dir dataset --lradj cosine --seed 2021 --output "$out" --reference-config "$reference" \
        2>&1 | tee "$out/logs/$dataset-timeft_fullrank.log"
    (cd "$trial" && sha256sum history.npy true.npy target_row.npy target_time.npy) > "$trial/paired-inputs.sha256"
done
