"""Replay synthetic news or an AG News CSV as Kafka events."""
import argparse
import csv
import itertools
import json
import math
import os
import random
import signal
import sys
import time
import uuid
from datetime import datetime, timezone

CATEGORIES = {1: 'World', 2: 'Sports', 3: 'Business', 4: 'Sci/Tech'}
SAMPLES = [
    ('World', 'Diplomats meet to discuss a new international trade agreement.'),
    ('Sports', 'The football club won the final after a late goal.'),
    ('Business', 'The company reported higher quarterly revenue and profits.'),
    ('Sci/Tech', 'Researchers developed a battery with improved energy storage.'),
    ('World', 'Delegates gathered for a global climate summit.'),
    ('Sports', 'A tennis player advanced to the semifinal of the tournament.'),
    ('Business', 'The central bank announced its latest interest rate decision.'),
    ('Sci/Tech', 'Astronomers detected a previously unknown planet.'),
    ('World', 'International observers monitored the national election.'),
    ('Sports', 'The basketball team secured a victory in overtime.'),
    ('Business', 'Shares rose after the retailer published its earnings report.'),
    ('Sci/Tech', 'Engineers unveiled a new chip for machine learning applications.'),
]


def load_csv(path):
    """Standard AG News CSV: class index, title, description; optional header."""
    records = []
    with open(path, encoding='utf-8-sig', newline='') as f:
        for number, row in enumerate(csv.reader(f), 1):
            if not row:
                continue
            if number == 1 and row[0].strip().lower() in {'class index', 'class', 'label'}:
                continue
            if len(row) != 3:
                raise ValueError(f'CSV line {number}: expected 3 columns')
            try:
                category = CATEGORIES[int(row[0])]
            except (ValueError, KeyError) as exc:
                raise ValueError(f'CSV line {number}: class must be 1..4') from exc
            text = ' '.join(part.strip() for part in row[1:] if part.strip())
            if not text:
                raise ValueError(f'CSV line {number}: empty text')
            records.append((category, text))
    if not records:
        raise ValueError('CSV contains no news')
    return records


def make_event(record, source):
    category, text = record
    return {'id': str(uuid.uuid4()), 'text': text, 'source': source,
            'created_at': datetime.now(timezone.utc).isoformat(),
            'expected_category': category}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=20, help='0 = continuous')
    parser.add_argument('--rate', type=float, default=2, help='messages per second')
    parser.add_argument('--csv', help='AG News CSV, e.g. /data/test.csv')
    args = parser.parse_args(argv)
    if args.count < 0:
        parser.error('--count must be >= 0')
    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error('--rate must be finite and > 0')
    return args


def run(args):
    from confluent_kafka import Producer
    records = load_csv(args.csv) if args.csv else SAMPLES.copy()
    random.Random(42).shuffle(records)
    source = 'AG News' if args.csv else 'synthetic'
    topic = os.getenv('KAFKA_TOPIC', 'raw_news')
    producer = Producer({'bootstrap.servers': os.getenv('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092'),
                         'enable.idempotence': True, 'acks': 'all',
                         'message.timeout.ms': 30000})
    sent = delivered = failed = 0
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    def delivery(err, msg):
        nonlocal delivered, failed
        if err is not None:
            failed += 1
            print(f'DELIVERY ERROR: {err}', file=sys.stderr)
        else:
            delivered += 1
            if delivered <= 5 or delivered % 100 == 0:
                print(f'Delivered #{delivered}: {msg.topic()} partition={msg.partition()} offset={msg.offset()}')

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    print(f'Source={source}, topic={topic}, count={args.count}, rate={args.rate}/s')
    start = time.monotonic()
    try:
        for record in itertools.cycle(records):
            if stopped or failed or (args.count and sent >= args.count):
                break
            target = start + sent / args.rate
            while not stopped and not failed and time.monotonic() < target:
                producer.poll(min(0.1, max(0, target - time.monotonic())))
            if stopped or failed:
                break
            event = make_event(record, source)
            while not stopped and not failed:
                try:
                    producer.produce(topic, key=event['id'].encode(),
                                     value=json.dumps(event, ensure_ascii=False).encode(),
                                     on_delivery=delivery)
                    sent += 1
                    break
                except BufferError:
                    producer.poll(0.1)
            producer.poll(0)
    finally:
        pending = producer.flush(35)
        print(f'Summary: sent={sent}, delivered={delivered}, failed={failed}, pending={pending}')
    return 0 if failed == 0 and pending == 0 and sent == delivered else 1


if __name__ == '__main__':
    try:
        sys.exit(run(parse_args()))
    except (OSError, ValueError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
