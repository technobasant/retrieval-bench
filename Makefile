# The full run, in order. Latency experiments start only the engine under test.
ENGINES := pgvector-hnsw pgvector-ivfflat qdrant-hnsw opensearch-hnsw
DATASETS := scifact arguana webis-touche2020

.PHONY: up down wait data embed quality ann report smoke check

up:
	docker compose up -d
	$(MAKE) wait

# pg has a healthcheck; Qdrant and OpenSearch are polled over HTTP.
wait:
	@until docker compose exec -T pgvector pg_isready -U postgres >/dev/null 2>&1; do sleep 1; done
	@until curl -sf localhost:16333/readyz >/dev/null; do sleep 1; done
	@until curl -sf 'localhost:19200/_cluster/health?wait_for_status=yellow' >/dev/null; do sleep 2; done
	@echo engines ready

down:
	docker compose down -v

data:
	uv run rbench download

embed:
	uv sync --extra embed
	uv run rbench embed --model bge-small
	uv run rbench embed --model bge-base --dataset scifact --dataset arguana

quality: up
	for d in $(DATASETS); do uv run rbench quality $$d || exit 1; done

# One engine at a time: stop the others so they never share the CPUs being measured.
ann:
	for e in $(ENGINES); do \
	  svc=$${e%%-*}; docker compose stop >/dev/null; docker compose up -d $$svc; $(MAKE) -s wait-$$svc; \
	  uv run rbench ann $$e || exit 1; \
	done

wait-pgvector:
	@until docker compose exec -T pgvector pg_isready -U postgres >/dev/null 2>&1; do sleep 1; done
wait-qdrant:
	@until curl -sf localhost:16333/readyz >/dev/null; do sleep 1; done
wait-opensearch:
	@until curl -sf 'localhost:19200/_cluster/health?wait_for_status=yellow' >/dev/null; do sleep 2; done

report:
	uv run rbench report

smoke: up
	uv run rbench smoke

check:
	uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
