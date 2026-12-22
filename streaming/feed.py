"""Paced producer and a database-backed delivery check for the current run."""

import argparse
import itertools
import json
import os
import random
import time
from pathlib import Path
from uuid import uuid4

from confluent_kafka import Producer
from producer.main import SAMPLES, load_csv, make_event

from .core import MODELS, encode
from .db import connect, summary


def run(count, rate, model, timeout, csv_path, workers):
    if csv_path.is_file():
        records = load_csv(csv_path)
        source = "AG News"
    else:
        records = SAMPLES.copy()
        source = "synthetic"
    random.Random(42).shuffle(records)
    run_id = uuid4().hex[:12]
    print(
        f"Run {run_id} | {model} | {source} | target {rate}/s | count {count or 'continuous'}",
        flush=True,
    )
    producer = Producer(
        {
            "bootstrap.servers": os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:19092"),
            "enable.idempotence": True,
            "message.timeout.ms": 30000,
        }
    )
    producer.list_topics(timeout=15)
    failures = []

    def ack(err, _msg):
        if err:
            failures.append(str(err))

    start = time.monotonic()
    sent = 0
    due = start
    try:
        for record in itertools.cycle(records):
            if count and sent >= count:
                break
            if failures:
                raise RuntimeError(failures[0])
            while due > time.monotonic():
                producer.poll(min(0.1, max(0, due - time.monotonic())))
            event = make_event(record, source)
            event["run_id"] = run_id
            producer.produce(
                "raw_news",
                key=event["id"].encode(),
                value=encode(event),
                on_delivery=ack,
            )
            sent += 1
            due = max(due + 1 / rate, time.monotonic())
            producer.poll(0)
            if sent % 500 == 0:
                print(f"{run_id} sent={sent}", flush=True)
    finally:
        pending = producer.flush(35)
    if failures or pending:
        raise RuntimeError(f"Kafka failed={len(failures)} pending={pending}")
    print(f"Kafka delivered={sent}. Waiting for PostgreSQL ...", flush=True)
    until = time.monotonic() + timeout
    with connect() as conn:
        while True:
            result = summary(conn, run_id)
            if result["n"] >= sent or time.monotonic() > until:
                break
            time.sleep(0.5)
    print(
        f"run={run_id} stored={result['n']}/{sent} active_workers={result['workers']}/{workers}",
        flush=True,
    )
    if (
        result["n"] != sent
        or result["unique_ids"] != sent
        or result["models"] != 1
        or result["model"] != model
    ):
        raise RuntimeError(f"Check failed: {result}")
    duration = float(result["duration"])
    print(
        f"PASS {run_id} | e2e p95={result['p95_ms']} ms | observed rate={sent / max(0.001, duration):.2f}/s",
        flush=True,
    )
    if result["workers"] != workers:
        print(
            "Warning: some configured workers did not handle any events in this run.",
            flush=True,
        )
    print(
        "RESULT_JSON "
        + json.dumps(
            {
                "run_id": run_id,
                "model": model,
                "source": source,
                "configured_workers": workers,
                "active_workers": result["workers"],
                "target_per_sec": rate,
                "stored": sent,
                "duration_sec": duration,
                "p95_ms": float(result["p95_ms"]),
                "observed_per_sec": round(sent / max(0.001, duration), 2),
            }
        ),
        flush=True,
    )
    return run_id


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--rate", type=int, default=5)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--csv", type=Path, default=Path("/data/test.csv"))
    a = p.parse_args()
    if a.rate < 1 or a.count < 0 or a.timeout < 1:
        p.error("Invalid count, rate or timeout")
    run(a.count, a.rate, a.model, a.timeout, a.csv, a.workers)
