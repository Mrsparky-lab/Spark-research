#!/usr/bin/env python3
"""pincalib.py LIVE.json TARGET.json: give a research config's calibration file the live table (costs), keep its
own meta (shape id), so draft-depth decisions equal the live engine's and exactness can be tested. Backs up first."""
import json, shutil, sys, os
live, tgt = sys.argv[1], sys.argv[2]
bk = os.path.expanduser("~/p9b/calib-backup/" + os.path.basename(tgt))
os.makedirs(os.path.dirname(bk), exist_ok=True)
if not os.path.exists(bk): shutil.copy(tgt, bk)
a = json.load(open(live)); b = json.load(open(bk))
out = {k: (b[k] if k == "meta" else v) for k, v in a.items()}
out["meta"]["pinned_from"] = os.path.basename(live)
json.dump(out, open("/tmp/pinned.json", "w"))
print("pinned", tgt, "verify[0]", out["verify"][0])
