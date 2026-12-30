import sys
p = sys.argv[1]
s = open(p).read()
hook = r'''
        // ---- p11 activation dump (MrSparky Part 11) ----
        {
            static const char * p11_dir = getenv("P11_DUMP_DIR");
            static const int p11_down_max = getenv("P11_DOWN_MAX") ? atoi(getenv("P11_DOWN_MAX")) : 0;
            if (p11_dir) {
                int il = -1; sscanf(wname.c_str(), "blk.%d.", &il);
                const bool is_up = wname.find("ffn_up_exps") != std::string::npos || wname.find("ffn_gate_up_exps") != std::string::npos;
                const bool is_down = wname.find("ffn_down_exps") != std::string::npos;
                static std::map<std::string, FILE *> p11_files;
                static std::map<int, long> p11_down_count;
                auto p11_open = [&](const std::string & name) -> FILE * {
                    auto it = p11_files.find(name);
                    if (it != p11_files.end()) return it->second;
                    FILE * f = fopen((std::string(p11_dir) + "/" + name).c_str(), "ab");
                    GGML_ASSERT(f);
                    p11_files[name] = f; return f;
                };
                const int64_t ntok = src1->ne[2];
                const int64_t ncol = src1->ne[0];
                std::vector<ggml_fp16_t> h(ncol);
                std::vector<int32_t> idrow(n_ids);
                if (il >= 0 && is_up) {
                    FILE * fx = p11_open("L" + std::to_string(il) + ".x");
                    FILE * fi = p11_open("L" + std::to_string(il) + ".ids");
                    for (int64_t row = 0; row < ntok; ++row) {
                        const float * x = (const float *) (data + row * src1->nb[2]);
                        ggml_fp32_to_fp16_row(x, h.data(), ncol);
                        fwrite(h.data(), sizeof(ggml_fp16_t), ncol, fx);
                        for (int64_t k = 0; k < n_ids; ++k) idrow[k] = *(const int32_t *) (m_ids.data() + row * ids->nb[1] + k * ids->nb[0]);
                        fwrite(idrow.data(), sizeof(int32_t), n_ids, fi);
                    }
                }
                if (il >= 0 && is_down && p11_down_count[il] < p11_down_max) {
                    FILE * fx = p11_open("L" + std::to_string(il) + ".dx");
                    FILE * fi = p11_open("L" + std::to_string(il) + ".dids");
                    for (int64_t row = 0; row < ntok; ++row) {
                        for (int64_t k = 0; k < n_ids; ++k) {
                            const float * x = (const float *) (data + (k % src1->ne[1]) * src1->nb[1] + row * src1->nb[2]);
                            ggml_fp32_to_fp16_row(x, h.data(), ncol);
                            fwrite(h.data(), sizeof(ggml_fp16_t), ncol, fx);
                            idrow[k] = *(const int32_t *) (m_ids.data() + row * ids->nb[1] + k * ids->nb[0]);
                        }
                        fwrite(idrow.data(), sizeof(int32_t), n_ids, fi);
                    }
                    p11_down_count[il] += ntok;
                }
                static int p11_calls = 0;
                if (++p11_calls % 256 == 0) for (auto & kv : p11_files) fflush(kv.second);
            }
        }
        // ---- end p11 ----
'''
anchor = "        ggml_backend_tensor_get(ids, m_ids.data(), 0, ggml_nbytes(ids));\n"
assert s.count(anchor) == 1
s = s.replace(anchor, anchor + hook)
s = s.replace("#include <mutex>\n", "#include <mutex>\n#include <map>\n#include <cstdlib>\n", 1)
open(p, "w").write(s)
print("patched")
