"""
Upload all project files directly to Hugging Face Spaces.
Run this ONCE from the project directory.
"""
from huggingface_hub import HfApi
import os, time

SPACE_ID = "jayesh1234343/Qwen-2.5-FineTunning"
TOKEN    = os.getenv("HF_TOKEN")   # set in your .env file — never hardcode!

FILES = [
    "app.py",
    "index.html",
    "requirements.txt",
    "Dockerfile",
    "README.md",
]

api = HfApi()

for filename in FILES:
    if not os.path.exists(filename):
        print(f"WARNING: Skipping {filename} - not found locally")
        continue

    for attempt in range(1, 4):
        try:
            print(f"Uploading {filename} (attempt {attempt})...")
            api.upload_file(
                path_or_fileobj=filename,
                path_in_repo=filename,
                repo_id=SPACE_ID,
                repo_type="space",
                token=TOKEN,
            )
            print(f"OK: {filename} uploaded!")
            break
        except Exception as e:
            print(f"ERROR: {e}")
            if attempt < 3:
                print("Retrying in 5s...")
                time.sleep(5)
            else:
                print(f"Failed: {filename}")

print("\nDone! Check: https://huggingface.co/spaces/" + SPACE_ID)
