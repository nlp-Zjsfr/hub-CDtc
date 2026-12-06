import subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    for args in [['download_model.py'],['prepare_data.py'],['baselines.py'],['neural.py','frozen'],['neural.py','lora'],['verify.py'],['report.py']]:
        subprocess.run([sys.executable,'-B','-u','-X','utf8',*args],cwd=ROOT,check=True)
