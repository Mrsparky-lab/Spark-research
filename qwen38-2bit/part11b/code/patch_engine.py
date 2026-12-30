"""Part 11b: per-expert mixed precision in llama.cpp via expert groups.
Each MoE layer may carry G groups of expert tensors (blk.L.ffn_{gate,up,down}_exps_g{G}.weight, any type) plus
two F32 lookup tables per group (blk.L.p11b_map_g{G}, blk.L.p11b_mask_g{G}, shape [1, n_expert]):
map[e] = row of expert e inside group G (or a redirect row if e is not in G), mask[e] = 1 if e is in G else 0.
The router runs once; each group runs mul_mat_id on all selected slots with masked weights; group outputs are summed.
The original ffn_*_exps tensors are skipped (not loaded) when groups are present (loaded with --shard on top of the base GGUF).
"""
import re, sys
R = sys.argv[1]
def sub(path, old, new, count=1):
    s = open(f"{R}/{path}").read()
    assert s.count(old) == count, (path, old[:60], s.count(old))
    s = s.replace(old, new)
    open(f"{R}/{path}", "w").write(s)

sub("src/llama-arch.h", "    LLM_TENSOR_FFN_GATE_EXPS,\n",
    "    LLM_TENSOR_FFN_GATE_EXPS,\n    LLM_TENSOR_P11B_GATE_EXPS,\n    LLM_TENSOR_P11B_UP_EXPS,\n    LLM_TENSOR_P11B_DOWN_EXPS,\n    LLM_TENSOR_P11B_MAP,\n    LLM_TENSOR_P11B_MASK,\n")
sub("src/llama-arch.cpp", "    { LLM_TENSOR_FFN_GATE_EXPS,                          \"blk.%d.ffn_gate_exps\" },\n",
    "    { LLM_TENSOR_FFN_GATE_EXPS,                          \"blk.%d.ffn_gate_exps\" },\n"
    "    { LLM_TENSOR_P11B_GATE_EXPS, \"blk.%d.ffn_gate_exps_g%d\" },\n"
    "    { LLM_TENSOR_P11B_UP_EXPS,   \"blk.%d.ffn_up_exps_g%d\" },\n"
    "    { LLM_TENSOR_P11B_DOWN_EXPS, \"blk.%d.ffn_down_exps_g%d\" },\n"
    "    { LLM_TENSOR_P11B_MAP,       \"blk.%d.p11b_map_g%d\" },\n"
    "    { LLM_TENSOR_P11B_MASK,      \"blk.%d.p11b_mask_g%d\" },\n")
sub("src/llama-arch.cpp", "    {LLM_TENSOR_FFN_GATE_EXPS,              {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT_ID}},\n",
    "    {LLM_TENSOR_FFN_GATE_EXPS,              {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT_ID}},\n"
    "    {LLM_TENSOR_P11B_GATE_EXPS,             {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT_ID}},\n"
    "    {LLM_TENSOR_P11B_UP_EXPS,               {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT_ID}},\n"
    "    {LLM_TENSOR_P11B_DOWN_EXPS,             {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT_ID}},\n"
    "    {LLM_TENSOR_P11B_MAP,                   {LLM_TENSOR_LAYER_REPEATING, GGML_OP_GET_ROWS}},\n"
    "    {LLM_TENSOR_P11B_MASK,                  {LLM_TENSOR_LAYER_REPEATING, GGML_OP_GET_ROWS}},\n")
sub("src/llama-model.h", "    struct ggml_tensor * ffn_down_exps     = nullptr;\n",
    "    struct ggml_tensor * ffn_down_exps     = nullptr;\n"
    "    int p11b_ngroups = 0;\n"
    "    struct ggml_tensor * p11b_gate[8] = {}; struct ggml_tensor * p11b_up[8] = {}; struct ggml_tensor * p11b_down[8] = {};\n"
    "    struct ggml_tensor * p11b_map[8]  = {}; struct ggml_tensor * p11b_mask[8] = {};\n")
old = """        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);
"""
new = """        if (!(flags & TENSOR_SKIP) && ml.get_tensor_meta(tn(LLM_TENSOR_P11B_DOWN_EXPS, "weight", il, 0).str().c_str()) != nullptr) {
            // p11b: expert groups of mixed types replace the base expert tensors
            const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
            create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, skip);
            create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, skip);
            int ng = 0;
            for (int g = 0; g < 8; ++g) {
                const ggml_tensor * mg = ml.get_tensor_meta(tn(LLM_TENSOR_P11B_DOWN_EXPS, "weight", il, g).str().c_str());
                if (mg == nullptr) {
                    break;
                }
                const int64_t ne_g = mg->ne[2];
                layer.p11b_down[g] = create_tensor(tn(LLM_TENSOR_P11B_DOWN_EXPS, "weight", il, g), { n_ff_exp, n_embd, ne_g }, flags);
                layer.p11b_gate[g] = create_tensor(tn(LLM_TENSOR_P11B_GATE_EXPS, "weight", il, g), { n_embd, n_ff_exp, ne_g }, flags);
                layer.p11b_up[g]   = create_tensor(tn(LLM_TENSOR_P11B_UP_EXPS,   "weight", il, g), { n_embd, n_ff_exp, ne_g }, flags);
                layer.p11b_map[g]  = create_tensor(tn(LLM_TENSOR_P11B_MAP,  "weight", il, g), { 1, n_expert }, flags);
                layer.p11b_mask[g] = create_tensor(tn(LLM_TENSOR_P11B_MASK, "weight", il, g), { 1, n_expert }, flags);
                ng++;
            }
            layer.p11b_ngroups = ng;
        } else {
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);
        }
"""
sub("src/models/qwen4exp.cpp", old, new)
old = """    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
"""
new = """    ggml_tensor * moe_out = nullptr;
    if (model.layers[il].p11b_ngroups > 0) {
        // p11b: router once, then one masked mul_mat_id pass per expert group
        const auto & ly = model.layers[il];
        ggml_tensor * logits = build_lora_mm(ly.ffn_gate_inp, cur);
        if (logits->type != GGML_TYPE_F32 && logits->op == GGML_OP_MUL_MAT) {
            ggml_set_type(logits, GGML_TYPE_F32);
        }
        cb(logits, "ffn_moe_logits", il);
        for (int g = 0; g < ly.p11b_ngroups; ++g) {
            ggml_tensor * o = build_moe_ffn(cur, ly.ffn_gate_inp, nullptr,
                ly.p11b_up[g], nullptr, ly.p11b_gate[g], nullptr, ly.p11b_down[g], nullptr, nullptr,
                n_expert, n_expert_used, LLM_FFN_SILU, true, hparams.expert_weights_scale,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
                logits, nullptr, nullptr, nullptr, nullptr, 1e-5f, ly.p11b_map[g], ly.p11b_mask[g]);
            moe_out = moe_out == nullptr ? o : ggml_add(ctx0, moe_out, o);
        }
    } else {
    moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    }
"""
sub("src/models/qwen4exp.cpp", old, new)
# graph: extra optional params on the long build_moe_ffn overload
h = open(f"{R}/src/llama-graph.h").read()
i = h.index("             ggml_tensor * gate_up_exps_b = nullptr,")
j = h.index("float   post_exp_norm_eps = 1e-5f) const;", i)
h = h[:j] + "float   post_exp_norm_eps = 1e-5f,\n             ggml_tensor * p11b_map = nullptr,\n             ggml_tensor * p11b_mask = nullptr) const;" + h[j + len("float   post_exp_norm_eps = 1e-5f) const;"):]
open(f"{R}/src/llama-graph.h", "w").write(h)
sub("src/llama-graph.cpp", """         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps) const {
    const llm_arch arch = model.arch;""", """         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps,
         ggml_tensor * p11b_map,
         ggml_tensor * p11b_mask) const {
    const llm_arch arch = model.arch;""")
sub("src/llama-graph.cpp", """    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);
""", """    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);

    if (p11b_map != nullptr) {
        // p11b expert group: ids -> rows of this group (others redirected), weights of other groups masked to 0
        ggml_tensor * ids1 = ggml_reshape_1d(ctx0, ggml_cont(ctx0, selected_experts), n_expert_used * n_tokens);
        ggml_tensor * idsf = ggml_get_rows(ctx0, p11b_map, ids1);  // [1, n_expert_used*n_tokens]
        ggml_tensor * mk   = ggml_get_rows(ctx0, p11b_mask, ids1); // [1, n_expert_used*n_tokens]
        selected_experts = ggml_reshape_2d(ctx0, ggml_cast(ctx0, idsf, GGML_TYPE_I32), n_expert_used, n_tokens);
        cb(selected_experts, "ffn_moe_topk_p11b", il);
        weights = ggml_mul(ctx0, weights, ggml_reshape_3d(ctx0, mk, 1, n_expert_used, n_tokens));
        cb(weights, "ffn_moe_weights_p11b", il);
    }
""")
sub("tools/llama-bench/llama-bench.cpp", "            lmodel = llama_model_load_from_file(inst.model.c_str(), mparams);",
    """            if (const char * p11b_shard = getenv("P11B_SHARD")) {
                const char * p11b_paths[2] = { inst.model.c_str(), p11b_shard };
                lmodel = llama_model_load_from_splits(p11b_paths, 2, mparams);
            } else {
                lmodel = llama_model_load_from_file(inst.model.c_str(), mparams);
            }""")
print("patched")
