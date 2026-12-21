# install:   the command, its data and the polkit action (PREFIX=/usr/local, DESTDIR for packages)
# uninstall: the same files
# test:      every test (docker, podman, curl, the GPU tools and pkexec are shimmed; node for Model.js)
# check:     test, and verify the v2 file against the same manifest as the other clients
PREFIX ?= /usr/local
BINDIR = $(PREFIX)/bin
DATADIR = $(PREFIX)/share/local-ai
POLKITDIR ?= /usr/share/polkit-1/actions
SHELL := /bin/bash

.PHONY: install uninstall test check

install:
	install -Dm755 core/local-ai "$(DESTDIR)$(BINDIR)/local-ai"
	install -Dm644 core/recipes.json "$(DESTDIR)$(DATADIR)/recipes.json"
	install -Dm644 core/Model.js "$(DESTDIR)$(DATADIR)/Model.js"
	sed 's|@BINDIR@|$(BINDIR)|g' core/org.local-ai.policy.in >core/org.local-ai.policy
	install -Dm644 core/org.local-ai.policy "$(DESTDIR)$(POLKITDIR)/org.local-ai.policy"
	rm -f core/org.local-ai.policy

uninstall:
	rm -f "$(DESTDIR)$(BINDIR)/local-ai" "$(DESTDIR)$(POLKITDIR)/org.local-ai.policy"
	rm -rf "$(DESTDIR)$(DATADIR)"

test:
	bash test/all

check: test
	@jq -er '.files["plugin/v2/recipes.json"].sha256 + "  core/recipes.json"' ../dist/release.json | sha256sum --check
	@jq -e '.schemaVersion == "omarchy-local-ai/recipes/2" and (.gateway.image | test("@sha256:[0-9a-f]{64}$$")) and all(.hardware[].recipes[]; .image | test("@sha256:[0-9a-f]{64}$$"))' core/recipes.json >/dev/null
