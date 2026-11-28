from modelscope import snapshot_download
p = snapshot_download("Qwen/Qwen2.5-1.5B-Instruct",
                      local_dir=os.environ.get("QWEN_PATH", str(ROOT / "models" / "Qwen2.5-1.5B-Instruct")))
print("DOWNLOADED", p)