# The generated files and the checks; CI runs `make check`.
# A pull request does not commit the generated files (dist/, plugin/): they are built on main.
.PHONY: all check

all:
	python3 lab/generated.py

check:
	python3 -m unittest discover -s lab
	python3 lab/lab.py check
	python3 lab/generated.py --check
	sdk/test.sh
