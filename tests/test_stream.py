import unittest
from unittest.mock import Mock, patch

from producer.main import SAMPLES, make_event
from streaming.core import decode, encode, predict
from streaming.service import commit, process, send


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.event = make_event(SAMPLES[0], "synthetic")
        self.predictor = Mock()
        self.predictor.predict_batch.return_value = [
            {"category": "Sports", "confidence": 0.76}
        ]

    def test_stage2_and_no_label_leak(self):
        original = decode(encode(self.event))
        row = predict([original], self.predictor, "tfidf", "one")[0]
        self.assertEqual(row["run_id"], "stage2")
        self.predictor.predict_batch.assert_called_once_with([self.event["text"]])
        self.assertEqual(row["expected_category"], "World")
        self.assertEqual(row["category"], "Sports")
        self.assertEqual(decode(encode(row), classified=True), row)

    def test_missing_reference_is_allowed(self):
        del self.event["expected_category"]
        self.assertIsNone(decode(encode(self.event))["expected_category"])

    def test_invalid_payloads(self):
        for value in (None, b"[]"):
            with self.assertRaises(TypeError):
                decode(value)
        for value in (
            b"{}",
            b"broken",
            encode(dict(self.event, text="")),
            encode(dict(self.event, created_at="2025-01-01")),
            encode(dict(self.event, text="x\0y")),
        ):
            with self.assertRaises((ValueError, KeyError)):
                decode(value)

    def test_model_length_mismatch(self):
        self.predictor.predict_batch.return_value = []
        with self.assertRaises(ValueError):
            predict([self.event], self.predictor, "tfidf", "one")

    def test_publish_failure_is_fatal(self):
        producer = Mock()
        producer.flush.return_value = 1
        with self.assertRaises(RuntimeError):
            send(producer, [self.event])
        producer.flush.return_value = 0
        producer.produce.side_effect = lambda *a, **kw: kw["on_delivery"](
            "failure", None
        )
        with self.assertRaises(RuntimeError):
            send(producer, [self.event])

    def test_offsets_are_per_partition(self):
        messages = []
        for part, offset in [(0, 1), (2, 8), (0, 3)]:
            obj = Mock()
            obj.topic.return_value = "raw_news"
            obj.partition.return_value = part
            obj.offset.return_value = offset
            messages.append(obj)
        client = Mock()
        client.commit.return_value = []
        commit(client, messages)
        kw = client.commit.call_args.kwargs
        self.assertFalse(kw["asynchronous"])
        self.assertEqual(
            {(p.partition, p.offset) for p in kw["offsets"]}, {(0, 4), (2, 9)}
        )

    @patch("streaming.service.db.save")
    def test_poison_message_is_logged(self, save):
        record = Mock()
        record.topic.return_value = "raw_news"
        record.partition.return_value = 2
        record.offset.return_value = 3
        record.error.return_value = None
        record.value.return_value = b"{"
        producer = Mock()
        producer.flush.return_value = 0
        self.assertEqual(
            process([record], "consumer", None, self.predictor, "tfidf", producer), 0
        )
        save.assert_called_once_with(None, [], [("raw_news", 2, 3, "JSONDecodeError")])
        self.predictor.predict_batch.assert_not_called()

    @patch("streaming.service.db.save", side_effect=RuntimeError("db unavailable"))
    def test_database_failure_propagates(self, _save):
        record = Mock()
        record.error.return_value = None
        record.value.return_value = encode(
            predict([self.event], self.predictor, "tfidf", "worker")[0]
        )
        with self.assertRaisesRegex(RuntimeError, "db unavailable"):
            process([record], "writer", None)


if __name__ == "__main__":
    unittest.main()
