import requests
from transformers import AutoConfig,AutoTokenizer
from common import ROOT,MODEL_ID,REVISION,BASE,dump,sha


def download():
    BASE.mkdir(parents=True,exist_ok=True)
    names=['config.json','pytorch_model.bin','special_tokens_map.json','tokenizer_config.json','vocab.txt']
    for name in names:
        p=BASE/name
        if not p.exists():
            r=requests.get(f'https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}',timeout=180)
            r.raise_for_status()
            p.write_bytes(r.content)
    AutoConfig.from_pretrained(str(BASE)).save_pretrained(ROOT/'models/base_config')
    AutoTokenizer.from_pretrained(str(BASE)).save_pretrained(ROOT/'models/tokenizer')
    dump(ROOT/'models/base_manifest.json',dict(model=MODEL_ID,revision=REVISION,sha256={n:sha(BASE/n) for n in names}))


if __name__=='__main__':
    download()
