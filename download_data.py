from huggingface_hub import snapshot_download

print("Downloading CUAD contracts (this will take a minute)...")
# By removing allow_patterns, it will download the whole dataset folder (159MB)
snapshot_download(
    repo_id="theatticusproject/cuad",
    repo_type="dataset",
    local_dir="./data"
)
print("Download complete! Check your data folder.")
