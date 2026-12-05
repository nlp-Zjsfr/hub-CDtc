import csv
import math
from pathlib import Path
import tempfile
import unittest

from common import (PairExample, binary_label, binary_metrics, choose_threshold, normalise_record,
                    read_tsv, require_empty_directory, resolve_columns, write_tsv)
from prepare_data import convert_records, resolve_splits
from run_comparison import write_comparison


class DataAndMetricTests(unittest.TestCase):
    def test_tsv_roundtrip_real_tabs_quotes_and_bom(self):
        rows = [PairExample('中文\t含制表符', '带"引号"的句子', 1), PairExample('短句', '较长的一句话', 0)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pairs.tsv'
            write_tsv(path, rows)
            self.assertIn(b'\t', path.read_bytes())
            self.assertNotIn(b'\\t', path.read_bytes())
            self.assertEqual(read_tsv(path), rows)
            with self.assertRaises(FileExistsError):
                write_tsv(path, rows)
            path.write_bytes(b'\xef\xbb\xbf' + path.read_bytes())
            self.assertEqual(read_tsv(path), rows)

    def test_headerless_and_score_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pairs.tsv'
            path.write_text('短\t长句\t1\n', encoding='utf-8')
            self.assertEqual(read_tsv(path), [PairExample('短', '长句', 1)])
            path.write_text('score\tsentence2\tsentence1\n0\t乙\t甲\n', encoding='utf-8')
            self.assertEqual(read_tsv(path), [PairExample('甲', '乙', 0)])

    def test_bad_tsv_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.tsv'
            for text in ('a\\tb\\t1\n', 'a\tb\t0.7\n', '\tb\t1\n', 'a\tb\n', ''):
                path.write_text(text, encoding='utf-8')
                with self.subTest(text=text), self.assertRaises(ValueError):
                    read_tsv(path)

    def test_label_conversion_does_not_truncate(self):
        self.assertEqual(binary_label(1.0), 1)
        self.assertEqual(binary_label(' 0 '), 0)
        for value in (-1, 2, 0.7, None, float('nan'), 'positive'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                binary_label(value)

    def test_dataset_columns_and_invalid_records(self):
        class Records(list):
            column_names = ['sentence1', 'sentence2', 'score']
        records = Records([{'sentence1': '甲', 'sentence2': '乙', 'score': 0}])
        self.assertEqual(convert_records(records), [PairExample('甲', '乙', 0)])
        self.assertEqual(resolve_columns(['query', 'title', 'label']), ('query', 'title', 'label'))
        self.assertEqual(resolve_columns(['a', 'b', 'c'], ('a', 'b', 'c')), ('a', 'b', 'c'))
        with self.assertRaises(ValueError):
            normalise_record({'a': None, 'b': '乙', 'c': 1}, ('a', 'b', 'c'))
        with self.assertRaises(ValueError):
            resolve_columns(['sentence1', 'sentence2', 'unknown'])

    def test_validation_never_falls_back_to_test(self):
        self.assertEqual(resolve_splits({'train': [], 'dev': [], 'test': []})['validation'], 'dev')
        with self.assertRaises(ValueError):
            resolve_splits({'train': [], 'test': []})

    def test_nonempty_directory_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'keep.txt').write_text('original', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                require_empty_directory(path)
            self.assertEqual((path / 'keep.txt').read_text(), 'original')

    def test_known_metrics_and_zero_division(self):
        result = binary_metrics([1, 0, 1, 0], [.9, .8, .2, .1])
        for name in ('accuracy', 'precision', 'recall', 'f1'):
            self.assertEqual(result[name], .5)
        self.assertEqual([result[name] for name in ('tp', 'fp', 'tn', 'fn')], [1, 1, 1, 1])
        self.assertEqual(binary_metrics([0, 0], [.1, .2])['f1'], 0)
        self.assertEqual(binary_metrics([1, 1], [.1, .2])['recall'], 0)

    def test_metrics_reject_bad_input(self):
        for labels, scores in (([], []), ([1], []), ([2], [.1]), ([1], [math.nan])):
            with self.subTest(labels=labels, scores=scores), self.assertRaises(ValueError):
                binary_metrics(labels, scores)

    def test_threshold_optimum_and_tied_scores(self):
        threshold, metrics = choose_threshold([0, 1, 1, 0], [.1, .4, .8, .2])
        self.assertEqual(threshold, .4)
        self.assertEqual(metrics['f1'], 1)
        threshold, metrics = choose_threshold([0, 1, 1], [.6, .6, .6])
        self.assertEqual(metrics, binary_metrics([0, 1, 1], [.6, .6, .6], threshold))
        self.assertAlmostEqual(metrics['f1'], .8)
        threshold, metrics = choose_threshold([0, 0], [.1, .2])
        self.assertGreater(threshold, .2)
        self.assertEqual(metrics['accuracy'], 1)

    def test_csv_contains_two_real_rows_and_rejects_mismatch(self):
        shared = {'train_sha256': 'train', 'validation_sha256': 'val', 'test_sha256': 'same',
                  'seed': 42, 'max_length': 16, 'batch_size': 2,
                  'base_model': 'tiny', 'accuracy': .75, 'f1': .8}
        rows = [{'model': kind, **shared} for kind in ('biencoder', 'crossencoder')]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'comparison.csv'
            write_comparison(path, rows)
            with path.open(encoding='utf-8-sig', newline='') as stream:
                actual = list(csv.DictReader(stream))
            self.assertEqual(len(actual), 2)
            self.assertEqual(float(actual[1]['f1']), .8)
            with self.assertRaises(FileExistsError):
                write_comparison(path, rows)
            rows[1]['test_sha256'] = 'different'
            with self.assertRaises(ValueError):
                write_comparison(Path(directory) / 'invalid.csv', rows)


if __name__ == '__main__':
    unittest.main()
