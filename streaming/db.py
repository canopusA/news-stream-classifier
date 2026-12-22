import os

import psycopg
from psycopg.rows import dict_row

DDL = """
CREATE TABLE IF NOT EXISTS news_predictions (
  event_id text NOT NULL, model text NOT NULL, run_id text NOT NULL,
  source text NOT NULL, body text NOT NULL, expected_category text,
  category text NOT NULL, confidence double precision NOT NULL CHECK(confidence BETWEEN 0 AND 1),
  worker text NOT NULL, inference_ms double precision NOT NULL,
  created_at timestamptz NOT NULL, processed_at timestamptz NOT NULL,
  stored_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  PRIMARY KEY(event_id,model)
);
CREATE INDEX IF NOT EXISTS news_predictions_by_run ON news_predictions(run_id,stored_at DESC);
CREATE INDEX IF NOT EXISTS news_predictions_recent ON news_predictions(stored_at DESC);
CREATE TABLE IF NOT EXISTS news_rejects (
  topic text, part integer, pos bigint, reason text NOT NULL,
  received_at timestamptz DEFAULT clock_timestamp(), PRIMARY KEY(topic,part,pos)
);
"""
INSERT = """
INSERT INTO news_predictions
(event_id, model, run_id, source, body, expected_category, category, confidence,
 worker, inference_ms, created_at, processed_at)
VALUES (%(id)s,%(model)s,%(run_id)s,%(source)s,%(text)s,%(expected_category)s,
 %(category)s,%(confidence)s,%(worker)s,%(inference_ms)s,%(created_at)s,%(processed_at)s)
ON CONFLICT (event_id,model) DO NOTHING
"""


def connect():
    return psycopg.connect(
        os.getenv("NEWS_DSN", ""),
        autocommit=True,
        connect_timeout=6,
        row_factory=dict_row,
    )


def save(conn, rows, errors):
    with conn.transaction(), conn.cursor() as cur:
        if rows:
            cur.executemany(INSERT, rows)
        if errors:
            cur.executemany(
                """INSERT INTO news_rejects(topic,part,pos,reason)
                            VALUES(%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
                errors,
            )


def summary(conn, run):
    return conn.execute(
        """
        SELECT count(*) n, count(DISTINCT event_id) unique_ids,
            count(DISTINCT worker) workers, min(model) model, count(DISTINCT model) models,
            round(extract(epoch FROM (max(stored_at)-min(created_at)))::numeric,3) duration,
            round((percentile_cont(.95) WITHIN GROUP
                (ORDER BY extract(epoch FROM (stored_at-created_at))*1000))::numeric,1) p95_ms
        FROM news_predictions WHERE run_id=%s""",
        (run,),
    ).fetchone()
