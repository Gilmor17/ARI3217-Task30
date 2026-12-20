# The pipeline as a program (Session 5). Every target is a command you already know.
# Recipe lines start with ">" instead of a TAB (set on the next line), so copy-pasting cannot break them.
.RECIPEPREFIX := >
# One version, in one place: pyproject.toml. Everything else reads it.
VERSION := $(shell python3 -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])")
IMAGE ?= ids
# Each image also carries the commit it was built from, so a tag is never reused for different code.
GIT_SHA := $(shell git rev-parse --short HEAD 2>/dev/null || echo nogit)
SOURCE ?=
LABELS := $(if $(SOURCE),--label org.opencontainers.image.source=$(SOURCE))
GATE_SPLIT ?= holdout

.PHONY: install lint test validate gate build up version publish ci train register champion

install:
> python3 -m pip install -r requirements.txt
> python3 -m pip install --no-deps -e ".[dev]"

lint:
> ruff check src tests

test:
> pytest -q

validate:
> ids-validate

gate:
> ids-gate --split $(GATE_SPLIT)

build:
> docker build --build-arg APP_VERSION=$(VERSION) -t $(IMAGE):$(VERSION) -t $(IMAGE):$(VERSION)-$(GIT_SHA) $(LABELS) .

up:
> APP_VERSION=$(VERSION) docker compose up -d --build

version:
> @echo $(VERSION)

publish:
> docker push $(IMAGE):$(VERSION)
> docker push $(IMAGE):$(VERSION)-$(GIT_SHA)

# The whole pipeline, in order. make stops at the first command that exits non-zero.
ci: lint test validate gate build

# Session 6: train and record a run; register it only if it passed the gate and came from committed code.
train:
> ids-train

register: train
> ids-registry register

# Session 6, Stage 15: a rollback is an alias move and an API restart. Usage: make champion V=1
champion:
> ids-registry alias champion $(V)
> docker compose restart api
