import subprocess
import sys

if __name__ == "__main__":
    subprocess.run([
        sys.executable, "-m", "voila", "giabao.ipynb",
        "--theme=dark",
        "--page_title=GIABAO - Cinematic Data Lab"
    ])