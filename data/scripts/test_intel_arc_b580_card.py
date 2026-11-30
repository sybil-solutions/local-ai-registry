import pathlib
import sys

# Ensure the repository root is on the import path so we can import lab.lab
repo_root = pathlib.Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from lab.lab import card

def test_intel_arc_b580_card():
    """Validate that the newly added Intel Arc B580 card definition can be loaded."""
    c = card("intel-arc-b580-12gb")
    assert c["vendor"] == "intel", "Vendor should be 'intel'"
    match = c.get("match", {})
    assert match.get("backend") == "intel", "Backend should be 'intel'"
    assert match.get("vramGb") == 12, "VRAM should be 12 GB"
    # Accept either of the provided names
    names = match.get("names", [])
    assert any(name in ["arc-b580-12gb", "b580"] for name in names), "Card names should include 'arc-b580-12gb' or 'b580'"