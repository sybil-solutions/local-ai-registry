# The generated files and their checks; CI runs `make check`.
.PHONY: all check bundle serve check-live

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
	python3 lab/release.py --archive dist/registry.tar.gz

serve:
	node --experimental-strip-types site/scripts/serve.mjs

check-live:
	python3 lab/check_live.py --raw https://raw.githubusercontent.com/sybil-solutions/local-ai-registry/main
