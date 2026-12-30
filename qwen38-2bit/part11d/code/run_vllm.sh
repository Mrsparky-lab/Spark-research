#!/bin/bash
# run_vllm.sh NAME HE(he|no) DRAFT(mtp|none) [UTIL]
NAME=$1; HE=$2; DRAFT=$3; UTIL=${4:-0.68}
R=~/p11d/res/$NAME; mkdir -p $R; C=~/p11d/vcache
log(){ echo "$(date +%T) $NAME $*" | tee -a ~/p11d/eval.log; }
SPEC=""; [ "$DRAFT" = mtp ] && SPEC="--speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":4}"
echo "$(awk "/MemAvailable/{print \$2}" /proc/meminfo)" > $R/mem_before_kb
~/p11d/scripts/memsamp.sh $R/mem.log & SAMP=$!
trap "kill $SAMP 2>/dev/null; docker rm -f p11d-vllm >/dev/null 2>&1" EXIT
docker rm -f p11d-vllm >/dev/null 2>&1
docker run -d --name p11d-vllm --gpus all --ipc host --network host --shm-size=16g --memory 95g \
  --ulimit memlock=-1 --ulimit stack=67108864 --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  -e HF_HUB_OFFLINE=1 -e VLLM_PLE_TABLE_MEMORY=disk -e B12X_DISK_BACKEND=io_uring -e CUTE_DSL_ARCH=sm_121a -e SAFETENSORS_FAST_GPU=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e VLLM_SSM_CONV_STATE_LAYOUT=DS -e VLLM_USE_AOT_COMPILE=1 -e VLLM_USE_MEGA_AOT_ARTIFACT=1 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e B12X_POLICY_MODE=auto -e VLLM_MXFP8_LM_HEAD=1 -e VLLM_B12X_MOE_FP4_LAYER_MAX_INPUT_SCALE=w13 \
  -e VLLM_B12X_MOE_FP4_FORCE_A16=1 -e B12X_W4A16_A4_PREFILL=1 -e TORCHINDUCTOR_COMPILE_THREADS=2 -e PYTHONUNBUFFERED=1 \
  -v $HOME/p11d/models/fp4:/models/fp4:ro -v $C/vllm:/root/.cache/vllm -v $C/flashinfer:/root/.cache/flashinfer -v $C/triton:/root/.triton -v $C/b12x:/root/.cache/b12x \
  --entrypoint vllm eugr/spark-vllm-b12x:latest serve /models/fp4 --served-model-name p11dport --host 127.0.0.1 --port 18413 \
  --tensor-parallel-size 1 --mamba-cache-mode align --enable-prefix-caching --enable-chunked-prefill --dtype bfloat16 --kv-cache-dtype fp8 \
  --quantization modelopt_mixed --block-size 16 --load-format b12x --max-model-len 16384 --max-num-seqs 2 --max-num-batched-tokens 1024 --max-cudagraph-capture-size 8 \
  $SPEC --gdn-decode-kernel b12x --linear-backend b12x --moe-backend b12x --no-enable-flashinfer-autotune --language-model-only \
  --reasoning-parser qwen3 --compilation-config "{\"pass_config\":{\"fuse_act_quant\":true}}" --gpu-memory-utilization $UTIL --kv-cache-memory-bytes 4000000000 > $R/cid 2>$R/docker.err
docker logs -f p11d-vllm > $R/server.log 2>&1 &
for i in $(seq 1 180); do curl -sf http://127.0.0.1:18413/v1/models >/dev/null && break; docker ps -q -f name=p11d-vllm | grep -q . || break; sleep 10; done
sleep 1
curl -sf http://127.0.0.1:18413/v1/models >/dev/null || { log "server failed"; tail -30 $R/server.log; exit 1; }
log "server up ($DRAFT, util $UTIL)"
python3 -I ~/p11d/scripts/speed.py --base http://127.0.0.1:18413/v1 --model p11dport --out $R > $R/speed.log 2>&1
log "speed $(tail -1 $R/speed.log)"
if [ "$HE" = he ]; then
  log he start
  python3 -I ~/p11d/scripts/humaneval_run.py --base http://127.0.0.1:18413/v1 --model p11dport --out $R/he --data ~/p11b/evaldata/humaneval.jsonl > $R/he.log 2>&1
  log "he $(tail -1 $R/he.log)"
fi
sleep 1
log done
