"""Install a release in an empty directory and use both SDKs against a real loopback server."""
from contextlib import contextmanager
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
import zipfile

sys.path[:0] = [str(Path(__file__).resolve().parent / "python"), str(Path(__file__).resolve().parents[1] / "lab")]
import check_live
import local_ai_registry as sdk
import release


def check_cache(files, cat):
    # Use the actual default URL without contacting the public service.
    urls = []
    data = files["catalog.json"][:-1] + b" "

    def get(req, timeout):
        urls.append(req.full_url)
        return io.BytesIO(files["release.json"] if req.full_url == sdk.RELEASE_URL else data)

    with patch("urllib.request.urlopen", side_effect=get), patch.object(sdk.time, "monotonic", return_value=0) as clock:
        try:
            sdk.catalog()
        except ValueError as exc:
            assert "hash mismatch" in str(exc)
        else:
            raise AssertionError("a corrupt release was cached")
        data = files["catalog.json"]
        assert sdk.catalog() == sdk.catalog() == cat
        rid = json.loads(files["release.json"])["id"]
        assert urls == [sdk.RELEASE_URL, sdk.RELEASE_URL.replace("release.json", f"catalog.json?release={rid}")] * 2
        clock.return_value = 301
        assert sdk.catalog() == cat and len(urls) == 6
        clock.return_value = 602
        data += b"\n"
        try:
            sdk.catalog()
        except ValueError as exc:
            assert "size limit" in str(exc)
        else:
            raise AssertionError("an oversized release was cached")


@contextmanager
def serve(cmd, cwd=None):
    with subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, text=True, encoding="utf-8") as server:
        try:
            url = server.stdout.readline().strip()
            assert url.startswith("http://127.0.0.1:"), "release server did not start"
            yield url
        finally:
            server.terminate()


def check_standalone(files):
    with tempfile.TemporaryDirectory(prefix="local ai ") as tmp:
        archive = Path(tmp) / "local-ai-server.zip"
        subprocess.run([sys.executable, "lab/release.py", "--server-zip", archive], check=True, timeout=30)
        with zipfile.ZipFile(archive) as package:
            package.extractall(tmp)
        root = Path(tmp) / "local-ai-server"
        cmd = ["node", "server.mjs", "--port", "0"]
        with serve(cmd, cwd=root) as url:
            check_live.check_api(url.rsplit("/", 1)[0], files, all_cards=True)
            # Import the two packaged clients from outside the source checkout.
            subprocess.run(["node", "--input-type=module", "-e", """
                import { catalog } from './sdk/js/index.js';
                import { readFileSync } from 'node:fs';
                import assert from 'node:assert/strict';
                assert.deepEqual(await catalog(process.argv[1]), JSON.parse(readFileSync('dist/catalog.json')));
            """, url], cwd=root, timeout=30, check=True)
            subprocess.run([sys.executable, "-I", "-c", """
import json, sys
from pathlib import Path
sys.path.insert(0, "sdk/python")
from local_ai_registry import catalog
assert catalog(sys.argv[1]) == json.loads(Path("dist/catalog.json").read_bytes())
""", url], cwd=root, timeout=30, check=True)
        (root / "dist/catalog.json").write_bytes(b"{}")
        failed = subprocess.run(cmd, cwd=root, capture_output=True, timeout=10)
        assert failed.returncode and b"catalog.json differs" in failed.stderr, "ZIP accepted a mixed release"


def main():
    files = release.render()
    cat = json.loads(files["catalog.json"])
    check_cache(files, cat)
    check_standalone(files)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, data in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(data)
        cmd = ["node", "--experimental-strip-types", "site/scripts/serve.mjs", "--bundle", tmp, "--port", "0"]
        with serve(cmd) as url:
            check_live.check_api(url.rsplit("/", 1)[0], files)
            assert sdk.catalog(url) == cat
            assert sdk.catalog(url.replace("release.json", "catalog.json")) == cat
            subprocess.run(["node", "sdk/test-release.mjs", url, sdk.RELEASE_URL], check=True, timeout=30)
        (root / "hardware.json").write_bytes(b"{}")
        failed = subprocess.run(cmd, capture_output=True, timeout=10)
        assert failed.returncode and b"hardware.json differs" in failed.stderr, "server accepted a mixed release"
    print("release ok: extracted server ZIP, all cards and picks, snapshot, both SDKs, cache expiry and corruption")


if __name__ == "__main__":
    main()
