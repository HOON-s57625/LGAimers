import os
import zipfile

def make_submission_zip():
    target = "baseline/open/baseline_submit.zip"
    source_dir = "baseline/open/baseline_submit"
    
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(source_dir):
            if "output" in root or "__pycache__" in root:
                continue
            for file in files:
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, source_dir)
                z.write(full_path, rel_path)
                print(f"Added to zip: {rel_path}")

    print(f"Created {target}, Size: {os.path.getsize(target) / (1024*1024):.2f} MB")

if __name__ == "__main__":
    make_submission_zip()
