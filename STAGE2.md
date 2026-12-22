# Stage 2 — News Producer

Extract the contents into the existing project root (next to docker-compose.yml).
Do not replace your .env or stop the existing services.

PowerShell, from the project root:

```powershell
docker compose -f docker-compose.yml -f docker-compose.stage2.yml run --rm --build producer --count 20 --rate 2
```

Expected: Summary: sent=20, delivered=20, failed=0, pending=0.

Read messages already in Kafka (up to 5; exits after 10 seconds without a message):

```powershell
docker compose exec kafka /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server kafka:19092 --topic raw_news --from-beginning --max-messages 5 --timeout-ms 10000
```

For continuous traffic, use --count 0 and stop with Ctrl+C. For AG News, place its standard test.csv (class index 1..4, title, description) in data/ and append --csv /data/test.csv. The default source is a set of 12 synthetic examples, repeated and assigned fresh event UUIDs. The expected_category field is a reference label for evaluation only and must not be used as a model input. The consumer must predict from text. No ML training is included at this stage.

Unit tests (from the project root, Python 3.10+):

```powershell
python -m unittest discover -s tests -p test_producer.py -v
```
