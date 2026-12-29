#!/usr/bin/env python3
"""Part 9a: combine the per-call GPU profile (Part 8b window W9), the route-log unions and the router bench into
achieved-bandwidth and removable-ms estimates. usage: python -I summarise9a.py <profile-W9.json> <res9a_route.json> <rbench.json> <out>"""
import json, sys
prof, route, rb, out = sys.argv[1:5]
P = json.load(open(prof)); R = json.load(open(route)); B = json.load(open(rb))["results"]
nw = P["windows"]
ms = {k: v["ms"] / nw for k, v in P["calls"].items()}
CEIL = 240.0            # measured GPU DRAM read 234-243 GB/s
HEAD_GBS = 248e6 / (ms["k_exl3_linear_v4.linear_kit"] * 1e-3) / 1e9   # head: 248 MB/rank, not prefetched
rows = 29158 / 6043     # W9 rows per window
br = R["by_rows"]
def interp(key):
    return br["4"][key] + (rows - 4) * (br["5"][key] - br["4"][key])
routed = interp("routed_MB_per_rank_obs") / 1e3                      # GB per rank per window
routed_mix = (0.585 * br["4"]["routed_MB_per_rank_obs"] + 0.415 * br["6"]["routed_MB_per_rank_obs"]) / 1e3
shared = R["shared_MB_per_rank_window"] / 1e3
sh_gu = shared * 2 / 3                                                # shared gate+up: L2-prefetched at site "f"
gu_ms, dn_ms = ms["k_x3ld_epi_v1.gateup"], ms["k_x3ld_epi_v1.down"]
ex = {"rows_per_window_W9": rows, "union_per_layer_est": interp("union_per_layer_obs"),
      "routed_GB_per_rank": routed, "routed_GB_alt_mix_4_6": routed_mix, "shared_GB_per_rank": shared,
      "kernel_ms": gu_ms + dn_ms, "gateup_ms": gu_ms, "down_ms": dn_ms,
      "GBps_all_bytes": (routed + shared) / (gu_ms + dn_ms) * 1e3,
      "GBps_dram_only(shared gate/up from L2)": (routed + shared - sh_gu) / (gu_ms + dn_ms) * 1e3,
      "gateup_GBps_dram": routed * 2 / 3 / gu_ms * 1e3, "gateup_GBps_all": (routed * 2 / 3 + sh_gu) / gu_ms * 1e3,
      "down_GBps": (routed / 3 + shared / 3) / dn_ms * 1e3}
t95 = 0.95 * CEIL
rem_gu = max(0, gu_ms - routed * 2 / 3 / t95 * 1e3); rem_dn = max(0, dn_ms - (routed / 3 + shared / 3) / t95 * 1e3)
ex["removable_ms_at_95pct"] = {"gateup": rem_gu, "down": rem_dn, "total": rem_gu + rem_dn,
                               "low_if_shared_gateup_not_in_L2": max(0, gu_ms - (routed * 2 / 3 + sh_gu) / t95 * 1e3) + rem_dn}
dense_GB = 40 * (4108804 + 1649668 + 26282500 / 2 + 26241028 / 2 + 4 * 2631684) / 1e9
d3 = ms["k_dense3_v1.linear"]
dense = {"GB_per_rank": dense_GB, "ms": d3, "apparent_GBps": dense_GB / d3 * 1e3,
         "ms_if_all_from_DRAM_at_head_rate": dense_GB / HEAD_GBS * 1e3,
         "note": "above the DRAM ceiling: L2 prefetch sites o/x (12 MiB each per layer) already stream part of these bytes during attention/exchange; removable ~0"}
rg = ms["k_router_gemv_v2.route"]
rgb = 384 * 5120 * 2 * 40 / 1e9
def pick(r, tag, mode):
    return [x["us_per_call"] for x in B if x["rows"] == r and x["tag"].startswith(tag) and x["mode"] == mode][0]
router = {"GB_per_window": rgb, "ms": rg, "us_per_call": rg / 40 * 1e3, "achieved_GBps": rgb / rg * 1e3,
          "floor_ms_at_ceiling": rgb / CEIL * 1e3,
          "bench_us_5rows": {t: {m: pick(5, t, m) for m in ("warm", "cold_events", "cold_graph")} for t in
                             ("deployed narrow nw2 +select+group", "narrow nw2 gemv only", "narrow nw8 +select+group", "wide nw8 ew1 +select")},
          "tail_us_5rows_warm": pick(5, "deployed", "warm") - pick(5, "narrow nw2 gemv only", "warm"),
          "removable_ms": {"nw8_config_only": 40 * (pick(5, "deployed", "warm") - pick(5, "narrow nw8", "warm")) / 1e3,
                           "parallel_tail_target_25us": max(0, rg - 40 * 25e-3),
                           "max_to_floor": rg - rgb / CEIL * 1e3}}
xc = ms["glue.exchange"]
exch = {"ms": xc, "calls_per_window": P["calls"]["glue.exchange"]["calls"] / nw, "us_per_call": xc / 80 * 1e3,
        "latency_floor_ms_12_16us": [80 * 12e-3, 80 * 16e-3],
        "removable_ms_realistic": [0.5, 1.2]}
total_GB = routed + shared + dense_GB + rgb + 0.248 + 0.315 + 0.042 + 0.079
floor = {"GB_per_rank_window": total_GB, "floor_ms_at_ceiling": total_GB / CEIL * 1e3,
         "gpu_ms_W9_eager": P["gpu_ms"] / nw, "verify_ms_W8_graphed": 39.85}
json.dump({"experts": ex, "dense3": dense, "router": router, "exchange": exch, "window_floor": floor,
           "head_GBps_reference": HEAD_GBS, "per_window_ms": {k: round(v, 3) for k, v in sorted(ms.items(), key=lambda kv: -kv[1])[:16]}},
          open(out, "w"), indent=1)
print(json.dumps({"experts": ex, "dense3": dense, "router": router, "exchange": exch, "window_floor": floor, "head": HEAD_GBS}, indent=1))
