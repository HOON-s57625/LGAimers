import os
import zipfile

SUBMIT_DIR = "./baseline/open/baseline_submit"
ZIP_PATH = "submit_zips/submit_v4_grandmaster.zip"

def create_zip():
    print(f"Zipping {SUBMIT_DIR} to {ZIP_PATH} using Python...")
    with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(SUBMIT_DIR):
            # Ignore __pycache__ or other junk if necessary
            for file in files:
                # Do not zip old submission files to save space
                if file.startswith("submission") and file.endswith(".csv"):
                    continue
                full_p = os.path.join(root, file)
                rel_p = os.path.relpath(full_p, SUBMIT_DIR)
                # Ensure Linux-compatible paths (forward slashes)
                rel_p = rel_p.replace("\\", "/")
                z.write(full_p, rel_p)
    print(f"Created {ZIP_PATH}! Size: {os.path.getsize(ZIP_PATH) / 1024 / 1024:.2f} MB")

if __name__ == "__main__":
    create_zip()
