#!/usr/bin/env bash
# Runs prepare, fit and evaluate in separate containers, with folders mounted where SageMaker
# mounts them and without network. Then checks that the result equals one `paysim train` run.
# This simulates SageMaker's folder contract locally; it does not call AWS.
set -euo pipefail

image=${1:?usage: sagemaker_smoke.sh IMAGE}
work=$(mktemp -d)
run=(docker run --rm --network none)
# The containers run as root, so on Linux they must also remove the files they wrote.
cleanup() {
  "${run[@]}" -v "$work":/w --entrypoint sh "$image" -c 'rm -rf /w/*' || true
  rm -rf "$work"
}
trap cleanup EXIT
mkdir -p "$work"/{raw,prepared,model,packed,evaluation,full}

echo "== sample data: a folder with a Parquet file, as Spark would write it"
"${run[@]}" -v "$work/raw":/out --entrypoint python "$image" \
  -m paysim_pipeline.synthetic --out /out/part-00000.parquet

own_data=(--set data.path=/opt/ml/processing/input --set data.source_url=null --set data.sha256=null)

echo "== prepare (Processing job)"
"${run[@]}" -v "$work/raw":/opt/ml/processing/input:ro -v "$work/prepared":/opt/ml/processing/output \
  "$image" prepare "${own_data[@]}" --output /opt/ml/processing/output

echo "== fit (Training job)"
"${run[@]}" -v "$work/prepared":/opt/ml/input/data/prepared:ro -v "$work/model":/opt/ml/model \
  "$image" fit --data /opt/ml/input/data/prepared --model-dir /opt/ml/model

# SageMaker packs /opt/ml/model into model.tar.gz and hands that to the next step.
tar -czf "$work/packed/model.tar.gz" -C "$work/model" .

echo "== evaluate (Processing job)"
"${run[@]}" -v "$work/prepared":/opt/ml/processing/prepared:ro \
  -v "$work/packed":/opt/ml/processing/model:ro -v "$work/evaluation":/opt/ml/processing/evaluation \
  "$image" evaluate --data /opt/ml/processing/prepared --model-dir /opt/ml/processing/model \
  --output /opt/ml/processing/evaluation

echo "== the same data through one paysim train"
"${run[@]}" -v "$work/raw":/opt/ml/processing/input:ro -v "$work/full":/out \
  "$image" train "${own_data[@]}" --set output.artifacts_dir=/out --run-id full

cmp "$work/evaluation/metrics.json" "$work/full/full/metrics.json"
echo "OK: the separate steps and paysim train give identical metrics"
