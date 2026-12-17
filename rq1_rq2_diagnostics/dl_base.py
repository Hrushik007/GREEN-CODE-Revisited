from huggingface_hub import list_repo_files, snapshot_download
fs = list_repo_files('facebook/opt-2.7b'); print(fs)
pat = ['*.json', '*.txt'] + (['*.safetensors'] if any(f.endswith('.safetensors') for f in fs) else ['*.bin'])
print(snapshot_download('facebook/opt-2.7b', allow_patterns=pat))
