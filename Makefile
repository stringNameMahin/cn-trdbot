IMAGE ?= yubi-mm
OUT ?= $(CURDIR)/out

.PHONY: build run test test-fast eval bench clean

build:
	docker build --target runtime -t $(IMAGE) .

run: build
	mkdir -p "$(OUT)" && chmod a+rwx "$(OUT)"
	docker run --rm -v "$(OUT):/app/out" $(IMAGE) demo

test:
	docker build --target test -t $(IMAGE)-test .
	docker run --rm $(IMAGE)-test

test-fast:
	uv run pytest -q -x

eval: build
	mkdir -p "$(OUT)" && chmod a+rwx "$(OUT)"
	docker run --rm -v "$(OUT):/app/out" $(IMAGE) eval

bench: build
	mkdir -p "$(OUT)" && chmod a+rwx "$(OUT)"
	docker run --rm -v "$(OUT):/app/out" $(IMAGE) bench

clean:
	rm -rf "$(OUT)" .pytest_cache .hypothesis
