# The generated files and their checks; CI runs `make check`.
.PHONY: all check bundle serve check-live check-submission
BASE ?= origin/main

all:
	python3 lab/catalog.py
	python3 lab/hardware.py
	python3 lab/export_plugin.py
	python3 lab/release.py

check:
	python3 -m unittest discover -s lab
	python3 lab/lab.py check
	python3 lab/catalog.py --check
	python3 lab/hardware.py --check
	python3 lab/export_plugin.py --check
	python3 lab/release.py --check
	sdk/test.sh
	python3 sdk/test-release.py

bundle: check
	python3 lab/release.py --archive dist/registry.tar.gz --server-zip dist/local-ai-server.zip

# Test the commit that will go to review. Image trust reads Git objects.
check-submission:
	@git rev-parse --verify "$(BASE)^{commit}" >/dev/null
	@test -z "$$(git status --porcelain --untracked-files=normal)" || { echo "Check the proposed commit in a clean checkout. Uncommitted files would be absent from CI."; exit 1; }
	git diff --check "$(BASE)...HEAD"
	$(MAKE) bundle
	$(MAKE) -C app check
	python3 lab/changes.py --base "$(BASE)"
	python3 lab/image_trust.py --base "$(BASE)"
	cd site && npm ci --ignore-scripts --no-audit --no-fund && NEXT_TELEMETRY_DISABLED=1 npm run build
	git diff --exit-code HEAD

serve:
	node --experimental-strip-types site/scripts/serve.mjs

check-live:
	python3 lab/check_live.py --all-cards --raw https://raw.githubusercontent.com/sybil-solutions/local-ai-registry/main
