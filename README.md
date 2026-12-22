# News Stream Classifier

Учебный проект: масштабируемая потоковая классификация новостей по тематикам.

## Этап 1 — инфраструктура

Реализованы конфигурация Kafka 4.1.1 (KRaft, без ZooKeeper), PostgreSQL 17,
автоматическое создание топиков, healthcheck и постоянные тома. Producer,
NLP Consumer, модель и Streamlit пока не реализованы.

Планируемый поток: Producer → Kafka (`raw_news`) → NLP Consumer → PostgreSQL
и Kafka (`classified_news`) → Web UI. Публикация результатов во второй топик
будет реализована на этапе Consumer.

## Запуск (Windows 11 / PowerShell)

Установи и запусти Docker Desktop в режиме Linux containers. Открой PowerShell
в корне проекта. Выполни один раз:

```powershell
Copy-Item .env.example .env
```

При желании поменяй пароль и порты в `.env` перед первым запуском.

```powershell
docker compose config --quiet
docker compose up -d
docker compose ps -a
docker compose logs kafka-init
```

При первом запуске образы скачиваются из Docker Hub. Kafka и PostgreSQL должны
перейти в состояние `healthy`, а `kafka-init` завершиться с кодом 0
(`Exited (0)` — нормальное состояние одноразового сервиса).

## Проверка

Выполни сценарий проверки (запускает основные сервисы, повторяет безопасное
создание топиков, проверяет их партиции и SQL-запрос к PostgreSQL):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\check-infra.ps1
```

Или проверь вручную:

```powershell
docker compose exec -T kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server kafka:19092 --list
docker compose exec -T kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server kafka:19092 --describe --topic raw_news
docker compose exec -T kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server kafka:19092 --describe --topic classified_news
docker compose exec -T postgres psql -U news_user -d news_db -c "SELECT 1;"
```

Последняя команда предполагает стандартные имя пользователя и БД из `.env.example`.
В списке должны присутствовать `raw_news` и `classified_news`, у каждого — 3 партиции.
Запрос к БД должен вернуть 1.

Для диагностики:

```powershell
docker compose logs --tail 100 kafka postgres kafka-init
```

## Подключение

| Сервис | Из Windows (по умолчанию) | Из контейнеров Compose |
| --- | --- | --- |
| Kafka | localhost:9092 | kafka:19092 |
| PostgreSQL | localhost:5432 | postgres:5432 |

Порты опубликованы только на loopback. Конфигурация предназначена для локальной
разработки, не для production. Если порт занят, измени соответствующий `*_PORT`
в `.env` и повтори `docker compose up -d`.

## Остановка

```powershell
docker compose down
```

Данные сохраняются в именованных томах. `docker compose down -v` **удаляет все
данные Kafka и PostgreSQL**, поэтому используй только для намеренного сброса.

## Масштабируемость

Три партиции каждого топика позволят распределить обработку между тремя активными
consumers одной группы. Пока используется один Kafka-брокер (репликация 1):
это учебная конфигурация, без отказоустойчивости. Измерение пропускной способности
и запуск нескольких consumers — последующие этапы.

## Структура

- `producer/` — источник потока (следующий этап).
- `consumer/` — классификация сообщений.
- `ml/`, `models/`, `data/` — обучение модели, артефакты и данные.
- `dashboard/` — Web UI.
- `tests/` — тесты приложения.
- `scripts/check-infra.ps1` — проверка инфраструктуры.

Справочные материалы: [Apache Kafka Docker](https://hub.docker.com/r/apache/kafka/),
[PostgreSQL Docker](https://hub.docker.com/_/postgres).
