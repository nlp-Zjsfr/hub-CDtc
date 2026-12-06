"""预训练权重保存在用户缓存，不复制进作业目录。"""
import requests
from common import BASE, MODEL_ID, REVISION, dump, ROOT, sha


def download():
    BASE.mkdir(parents=True, exist_ok=True)
    names = ['config.json', 'pytorch_model.bin', 'special_tokens_map.json', 'tokenizer_config.json', 'vocab.txt']
    for name in names:
        path = BASE / name
        if not path.exists():
            r = requests.get(f'https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}', timeout=180)
            r.raise_for_status()
            path.write_bytes(r.content)
    dump(ROOT / 'models/base_manifest.json', dict(model=MODEL_ID, revision=REVISION, sha256={n:sha(BASE/n) for n in names}))


if __name__ == '__main__':
    download()
