#!/bin/bash
# p15: trellis builds with ik_llama.cpp (layers 0-39 experts; MTP layer 40 experts at Q4_K, not used, has no imatrix)
cd ~/p15
flock gpu.lock bash scripts/kt_quant.sh kt-mix 'blk\.([0-9]|[1-3][0-9])\.ffn_(gate|up)_exps=iq2_kt,blk\.([0-9]|[1-3][0-9])\.ffn_down_exps=iq3_kt,blk\.40\.ffn_.*_exps=q4_K'
flock gpu.lock bash scripts/kt_quant.sh kt-2125 'blk\.([0-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps=iq2_kt,blk\.40\.ffn_.*_exps=q4_K'
flock gpu.lock bash scripts/kt_quant.sh kt-175 'blk\.([0-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps=iq1_kt,blk\.40\.ffn_.*_exps=q4_K'
