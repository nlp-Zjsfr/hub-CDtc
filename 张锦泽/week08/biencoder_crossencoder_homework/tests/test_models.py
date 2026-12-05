"""完全离线的真实 PyTorch/Transformers 检查，不下载权重。"""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from biencoder_model import BiEncoder
from common import (PairCollator, PairExample, load_checkpoint, make_loader, predict,
                    run_training, training_parser, write_tsv)


class ModelFlowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'tiny'
        self.source.mkdir()
        self.source.joinpath('vocab.txt').write_text(
            '\n'.join(['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', '我', '你', '好', '学', '习', '天', '气', '吗']),
            encoding='utf-8')
        self.tokenizer = BertTokenizerFast(vocab_file=str(self.source / 'vocab.txt'))
        self.tokenizer.save_pretrained(self.source)
        torch.manual_seed(7)
        torch.set_num_threads(1)
        config = BertConfig(vocab_size=len(self.tokenizer), hidden_size=16, num_hidden_layers=1,
                            num_attention_heads=2, intermediate_size=24, max_position_embeddings=32,
                            hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
        BertModel(config).save_pretrained(self.source)
        self.rows = [PairExample('你好', '你好', 1), PairExample('我学习', '天气好吗', 0),
                     PairExample('我学习', '学习', 1), PairExample('天气', '我', 0),
                     PairExample('好', '你好', 1)]

    def test_batch_padding_masks_and_singleton(self):
        bi = PairCollator(self.tokenizer, 'biencoder', 12)(self.rows[:2])
        self.assertEqual(tuple(bi['left']['input_ids'].shape), (2, 5))
        self.assertEqual(tuple(bi['right']['input_ids'].shape), (2, 6))
        self.assertEqual(bi['labels'].dtype, torch.long)
        self.assertEqual(bi['left']['attention_mask'][0, -1].item(), 0)
        cross = PairCollator(self.tokenizer, 'crossencoder', 8)(self.rows[:2])
        self.assertEqual(tuple(cross['inputs']['input_ids'].shape), (2, 8))
        self.assertTrue((cross['inputs']['token_type_ids'] == 1).any())
        loader = make_loader(self.rows, self.tokenizer, 'biencoder', 12, 2)
        self.assertEqual([len(batch['labels']) for batch in loader], [2, 2, 1])

    def test_padding_invariance_and_exact_checkpoint_reload(self):
        model = BiEncoder.from_pretrained(self.source, local_files_only=True).eval()
        short = self.tokenizer(['你好'], return_tensors='pt')
        padded = self.tokenizer(['你好', '我学习天气好吗'], padding=True, return_tensors='pt')
        with torch.no_grad():
            single = model.encode(short)
            self.assertTrue(torch.allclose(single[0], model.encode(padded)[0], atol=1e-6))
            self.assertTrue(torch.allclose(single.norm(dim=-1), torch.ones(1), atol=1e-6))
        checkpoint = self.root / 'checkpoint'
        model.save_pretrained(checkpoint)
        restored = BiEncoder.from_pretrained(checkpoint, local_files_only=True).eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(single, restored.encode(short)))

    def test_eval_loss_weights_last_partial_batch(self):
        model = BiEncoder.from_pretrained(self.source, local_files_only=True)
        batches = make_loader(self.rows, self.tokenizer, 'biencoder', 12, 2)
        singles = make_loader(self.rows, self.tokenizer, 'biencoder', 12, 1)
        labels, scores, batched = predict(model, batches, 'biencoder', torch.device('cpu'))
        labels_one, scores_one, individual = predict(model, singles, 'biencoder', torch.device('cpu'))
        self.assertEqual(labels, labels_one)
        self.assertTrue(torch.allclose(torch.tensor(scores), torch.tensor(scores_one), atol=1e-6))
        self.assertAlmostEqual(batched['loss'], individual['loss'], places=6)

    def test_training_cap_and_offline_reload_for_both_models(self):
        data = self.root / 'data'
        for split in ('train', 'validation', 'test'):
            write_tsv(data / f'{split}.tsv', self.rows)
        for kind in ('biencoder', 'crossencoder'):
            with self.subTest(kind=kind):
                args = training_parser(kind).parse_args([
                    '--model-name', str(self.source), '--data-dir', str(data),
                    '--output-dir', str(self.root / kind), '--epochs', '3', '--batch-size', '2',
                    '--max-length', '12', '--max-steps', '4', '--device', 'cpu', '--threads', '1',
                    '--local-files-only'])
                with contextlib.redirect_stdout(io.StringIO()):
                    trained = run_training(kind, args)
                self.assertEqual(trained['trained_steps'], 4)
                history = json.loads((args.output_dir / 'history.json').read_text(encoding='utf-8'))
                self.assertEqual([row['step'] for row in history], [3, 4])
                self.assertTrue((args.output_dir / 'metrics.json').is_file())
                args.eval_only = True
                with contextlib.redirect_stdout(io.StringIO()):
                    reloaded = run_training(kind, args)
                for key in ('accuracy', 'precision', 'recall', 'f1', 'threshold', 'test_sha256', 'loss'):
                    self.assertEqual(trained[key], reloaded[key])
                with self.assertRaises(ValueError):
                    other = 'crossencoder' if kind == 'biencoder' else 'biencoder'
                    load_checkpoint(other, args.output_dir / 'checkpoint', torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
