import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np
from ml.dataset import split_dataset, CLASSES
from ml.inference import Predictor
from ml.train import parse_args, run
from ml.preprocessing import tokenize, stem_tokens

class TrainingTests(unittest.TestCase):
    def make_data(self, root):
        phrases = ['diplomatic foreign international election', 'football basketball tournament goal',
                   'finance stocks earnings bank', 'science research computer technology']
        for file in ('train.csv', 'test.csv'):
            with (root/file).open('w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                for label, phrase in enumerate(phrases, 1):
                    for i in range(20):
                        writer.writerow([label, phrase, f'{phrase} item {i}'])
    def test_split(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.make_data(root)
            train, val, test, protocol = split_dataset(root, 40, 40)
            self.assertEqual((len(train[0]), len(val[0]), len(test[0])), (32,8,40))
            self.assertEqual(set(train[1]), set(CLASSES))
            self.assertEqual(split_dataset(root,40,40)[3], protocol)
    def test_tokenization(self):
        self.assertEqual(tokenize('Football, PLAYERS!'), ['football', 'players'])
        self.assertEqual(stem_tokens('playing played'), ['play','play'])
    def test_tfidf_and_word2vec_save_reload(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.make_data(root)
            output = root/'models'
            base = ['--data-dir',str(root),'--output-dir',str(output),'--skip-download','--limit','0','--threads','1','--w2v-epochs','2','--mlp-epochs','2']
            for name in ('tfidf','word2vec'):
                metrics = run(parse_args(base+['--model',name]))
                pred = Predictor(name, output)
                probs = pred.probabilities(['football tournament','science research','zzzzzz'])
                self.assertEqual(probs.shape,(3,4))
                np.testing.assert_allclose(probs.sum(1), 1.0, atol=1e-6)
                self.assertIn(pred.predict('football')['category'], CLASSES)
                self.assertIn('test', metrics['models'][name])
            self.assertEqual(set(metrics['models']), {'tfidf','word2vec'})
            with self.assertRaises(ValueError):
                run(parse_args(base+['--model','tfidf','--limit','40']))

    @unittest.skipUnless(importlib.util.find_spec('transformers'), 'transformers not installed')
    def test_distilbert_offline_tiny(self):
        from transformers import DistilBertConfig, DistilBertForSequenceClassification, BertTokenizerFast
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.make_data(root)
            ckpt = root/'tiny'
            ckpt.mkdir()
            vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'football', 'science', 'finance', 'foreign']
            (ckpt/'vocab.txt').write_text('\n'.join(vocab), encoding='utf-8')
            tokenizer = BertTokenizerFast(vocab_file=str(ckpt/'vocab.txt'))
            tokenizer.save_pretrained(ckpt)
            model = DistilBertForSequenceClassification(DistilBertConfig(vocab_size=len(vocab), dim=16, hidden_dim=32, n_heads=2, n_layers=1, num_labels=4))
            model.save_pretrained(ckpt)
            args = parse_args(['--data-dir',str(root),'--output-dir',str(root/'models'),'--skip-download','--model','distilbert','--limit','40','--test-limit','40','--bert-checkpoint',str(ckpt),'--bert-epochs','1','--max-length','16','--threads','1'])
            metrics = run(args)
            probs = Predictor('distilbert',root/'models').probabilities(['football','science'])
            self.assertEqual(probs.shape,(2,4))
            np.testing.assert_allclose(probs.sum(1),1.0,atol=1e-6)
            self.assertIn('distilbert', metrics['models'])

if __name__ == '__main__':
    unittest.main()
