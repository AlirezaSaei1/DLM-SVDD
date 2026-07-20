import os
import subprocess

# Define the base directory for downloads
DATA_DIR = os.path.expanduser("YOUR_DATA_PATH")

# Official ImageNet 2012 Links
URLS = {
    "train": "LINK",
    "val": "LINK",
    "test": "LINK"
}

def setup():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created directory: {DATA_DIR}")

def download_images():
    for name in ["val", "test", "train"]:
        target = os.path.join(DATA_DIR, f"ILSVRC2012_img_{name}.tar")
        url = URLS[name]
        
        print(f"\n--- Starting download: {name} set ---")
        print(f"Destination: {target}")
        
        # -c: resume partially downloaded files
        # --show-progress: gives a progress bar in your .out log file
        cmd = f"wget -c {url} -O {target}"
        
        try:
            subprocess.run(cmd, shell=True, check=True)
            print(f"Successfully finished {name}")
        except subprocess.CalledProcessError as e:
            print(f"Error downloading {name}. If it's a timeout, just resubmit the job.")

if __name__ == "__main__":
    setup()
    download_images()