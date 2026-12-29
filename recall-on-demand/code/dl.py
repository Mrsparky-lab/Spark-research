import sys, os
sys.path.insert(0, os.path.expanduser("~/p4-work/pylib"))
from huggingface_hub import snapshot_download, hf_hub_download, list_repo_files

W = os.path.expanduser("~/p4-work")
what = sys.argv[1]
if what == "data":
    for rid, pat in [("openai/openai_humaneval", "test"), ("google-research-datasets/mbpp", "full/test"),
                     ("Salesforce/wikitext", "wikitext-103-raw-v1/test"), ("HuggingFaceH4/ultrachat_200k", "test_sft")]:
        fs = [f for f in list_repo_files(rid, repo_type="dataset") if f.endswith(".parquet") and pat in f]
        print(rid, fs, flush=True)
        for f in fs[:1]:
            print(hf_hub_download(rid, f, repo_type="dataset", local_dir=W + "/data/" + rid.split("/")[1]), flush=True)
else:
    for rid in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-14B-Instruct"]:
        p = snapshot_download(rid, local_dir=W + "/models/" + rid.split("/")[1],
                              allow_patterns=["*.json", "*.safetensors", "*.txt", "LICENSE"])
        print("done", rid, p, flush=True)
