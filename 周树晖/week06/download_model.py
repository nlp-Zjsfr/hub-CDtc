from huggingface_hub import snapshot_download
from common import CFG
if __name__=='__main__':
    snapshot_download(CFG['model_id'],revision=CFG['revision'],allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja','LICENSE'])
