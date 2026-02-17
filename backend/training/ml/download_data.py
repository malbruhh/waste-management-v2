import os
import requests
import zipfile
import shutil
import subprocess

def download_trashnet():
    # Relative to backend/training/ml/download_data.py
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_dir = os.path.join(base_dir, "data", "raw")
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        print(f"Created directory: {target_dir}")

    repo_url = "https://github.com/garythung/trashnet.git"
    clone_dir = os.path.join(target_dir, "trashnet_repo")

    if os.path.exists(clone_dir):
        print(f"Repository already exists at {clone_dir}")
    else:
        print(f"Cloning {repo_url}...")
        try:
            subprocess.run(["git", "clone", repo_url, clone_dir], check=True)
            print("Done cloning.")
        except subprocess.CalledProcessError as e:
            print(f"Error cloning repository: {e}")
            return

    possible_data_loc = os.path.join(clone_dir, "data", "dataset-resized")
    if os.path.exists(possible_data_loc):
        print(f"Dataset found at: {possible_data_loc}")
    else:
        print("Warning: unexpected repo structure. Please check data/raw/trashnet_repo manually.")

if __name__ == "__main__":
    download_trashnet()
