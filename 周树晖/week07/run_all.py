from prepare_data import prepare
from download_model import download
from train import run

if __name__ == '__main__':
    prepare()
    download()
    run()
    from report import report
    report()
