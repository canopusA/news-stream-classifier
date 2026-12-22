"""At-least-once Kafka processing. One group for each step."""

import os
import signal
import socket
import sys
import time
from pathlib import Path

from confluent_kafka import Consumer, KafkaException, Producer, TopicPartition

from . import db
from .core import decode, encode, predict

BOOT = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:19092")
WORKER = os.getenv("WORKER_ID") or socket.gethostname()
READY = Path(os.getenv("READY_FILE", "/tmp/news-ready"))


def send(producer, results):
    errors = []

    def report(error, _msg):
        if error is not None:
            errors.append(str(error))

    for row in results:
        producer.produce(
            "classified_news",
            value=encode(row),
            key=row["id"].encode(),
            on_delivery=report,
        )
    pending = producer.flush(35)
    if pending or errors:
        raise RuntimeError(
            f"unconfirmed Kafka delivery: pending={pending} errors={errors[:1]}"
        )


def commit(client, messages):
    offsets = {}
    for m in messages:
        key = (m.topic(), m.partition())
        offsets[key] = max(m.offset() + 1, offsets.get(key, 0))
    done = client.commit(
        offsets=[TopicPartition(t, p, n) for (t, p), n in offsets.items()],
        asynchronous=False,
    )
    for part in done or []:
        if part.error:
            raise KafkaException(part.error)


def process(messages, role, conn, predictor=None, name=None, producer=None):
    rows, bad = [], []
    for msg in messages:
        if msg.error():
            raise KafkaException(msg.error())
        try:
            rows.append(decode(msg.value(), classified=role == "writer"))
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
            bad.append((msg.topic(), msg.partition(), msg.offset(), type(exc).__name__))
    if role == "writer":
        db.save(conn, rows, bad)
    else:
        if bad:
            db.save(conn, [], bad)
        send(producer, predict(rows, predictor, name, WORKER))
    if bad:
        print("Rejected:", bad, flush=True)
    return len(rows)


def run(role):
    if role not in ("consumer", "writer"):
        raise ValueError(role)
    READY.unlink(missing_ok=True)
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    name = os.getenv("NLP_MODEL", "tfidf")
    predictor = producer = None
    if role == "consumer":
        from ml.inference import Predictor

        predictor = Predictor(name, os.getenv("MODEL_ROOT", "/models/nlp-v2"))
        print(
            "Loaded",
            name,
            predictor.predict("A tennis player won the tournament."),
            flush=True,
        )
        producer = Producer(
            {
                "bootstrap.servers": BOOT,
                "enable.idempotence": True,
                "message.timeout.ms": 30000,
                "linger.ms": 1,
            }
        )
    source = "raw_news" if role == "consumer" else "classified_news"
    group = "news-nlp-v1" if role == "consumer" else "news-db-v1"
    size = int(os.getenv("NEWS_BATCH", "16" if role == "consumer" else "128"))
    with db.connect() as conn:
        if role == "writer":
            conn.execute(db.DDL)
        client = Consumer(
            {
                "bootstrap.servers": BOOT,
                "group.id": group,
                "enable.auto.commit": False,
                "enable.auto.offset.store": False,
                "auto.offset.reset": "earliest",
                "session.timeout.ms": 10000,
                "partition.assignment.strategy": "range",
                "max.poll.interval.ms": 300000,
            }
        )

        def assigned(_client, parts):
            print(
                WORKER, source, "partitions", [p.partition for p in parts], flush=True
            )
            if parts:
                READY.touch()

        def revoked(*_):
            READY.unlink(missing_ok=True)

        client.subscribe(
            [source], on_assign=assigned, on_revoke=revoked, on_lost=revoked
        )
        total = 0
        last = time.monotonic()
        try:
            while not stopping:
                first = client.poll(0.5)
                if first is None:
                    if client.assignment():
                        READY.touch()
                    continue
                batch = [first]
                while len(batch) < size:
                    record = client.poll(0)
                    if record is None:
                        break
                    batch.append(record)
                total += process(batch, role, conn, predictor, name, producer)
                commit(client, batch)
                READY.touch()
                if total == 1 or time.monotonic() - last > 5:
                    print(f"{role} {WORKER}: processed={total}", flush=True)
                    last = time.monotonic()
        finally:
            client.close()
            READY.unlink(missing_ok=True)


if __name__ == "__main__":
    run(sys.argv[1])
