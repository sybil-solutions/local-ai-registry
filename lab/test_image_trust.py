import os
import re
from pathlib import Path
import tempfile
import subprocess
import unittest
from unittest.mock import MagicMock, Mock, patch
import urllib.error
from image_trust import BUILDERS, OFFICIAL, images, published, verify


class ImageTrustTest(unittest.TestCase):
    def test_git_comparison_finds_nested_images_and_ignores_tag_only_changes(self):
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                def git(*args):
                    return subprocess.check_output(["git", "-c", "user.name=Test", "-c",
                        "user.email=test@example.invalid", *args], text=True, stderr=subprocess.DEVNULL)
                git("init")
                path = Path("registry/engines/test.json")
                path.parent.mkdir(parents=True)
                digest = "a" * 64
                path.write_text('{"image":"ghcr.io/0xsero/gateway:old@sha256:' + digest + '"}', encoding="utf-8")
                git("add", ".")
                git("commit", "-m", "base")
                base = git("rev-parse", "HEAD").strip()
                path.write_text('{"image":"ghcr.io/0xsero/gateway:new@sha256:' + digest +
                    '","nested":{"image":"ghcr.io/0xsero/exl3xpu@sha256:' + "b" * 64 + '"}}', encoding="utf-8")
                git("add", ".")
                git("commit", "-m", "new image")
                self.assertEqual(images("HEAD") - images(base),
                    {"ghcr.io/0xsero/exl3xpu@sha256:" + "b" * 64})
                with self.assertRaises(subprocess.CalledProcessError):
                    images("missing-base")
            finally:
                os.chdir(old)

    def identity(self, image):
        run = Mock()
        verify(image, run)
        args, kwargs = run.call_args
        self.assertEqual(args[0][:5], ["gh", "attestation", "verify", "oci://" + image, "--repo"])
        self.assertIn("--deny-self-hosted-runners", args[0])
        self.assertTrue(kwargs["check"])
        self.assertEqual(kwargs["timeout"], 120)
        return args[0][5], re.compile(args[0][args[0].index("--cert-identity-regex") + 1])

    def test_verification_binds_publisher_workflow_and_branch(self):
        for name in ("gateway", "deepseek-v4.1-flash-spark"):
            repo, identity = self.identity(f"ghcr.io/0xsero/{name}@sha256:" + "a" * 64)
            self.assertEqual(repo, "0xSero/local-ai-images")
            base = "https://github.com/0xSero/local-ai-images/.github/workflows/release-image.yml@"
            self.assertTrue(identity.search(base + "refs/heads/main"))
            for ref in ["refs/heads/image/x", "refs/tags/b1", "refs/heads/main2"]:
                self.assertFalse(identity.search(base + ref), ref)
            self.assertFalse(identity.search("https://github.com/0xSero/local-ai-images/.github/workflows/other.yml@refs/heads/main"))

    def test_org_successors_use_only_the_canonical_main_publisher(self):
        for name in ("gateway", "glm53-flash-offload", "dsv41-flash-offload", "exl3xpu"):
            repo, identity = self.identity(f"ghcr.io/sybil-solutions/{name}@sha256:" + "a" * 64)
            self.assertEqual(repo, "sybil-solutions/local-ai-images")
            base = "https://github.com/sybil-solutions/local-ai-images/.github/workflows/"
            self.assertTrue(identity.search(base + "release-image.yml@refs/heads/main"))
            self.assertFalse(identity.search(base + "release-image.yml@refs/heads/feature"))
            self.assertFalse(identity.search(base + "other.yml@refs/heads/main"))
            self.assertFalse(identity.search("https://github.com/sybil-solutions/exl3xpu/.github/workflows/release-image.yml@refs/heads/main"))

    def test_org_gateway_also_accepts_the_multiarch_index_workflow(self):
        _, identity = self.identity("ghcr.io/sybil-solutions/gateway@sha256:" + "a" * 64)
        base = "https://github.com/sybil-solutions/local-ai-images/.github/workflows/"
        for workflow in ("release-image.yml", "multiarch-index.yml"):
            self.assertTrue(identity.search(base + workflow + "@refs/heads/main"), workflow)
            self.assertFalse(identity.search(base + workflow + "@refs/heads/feature"), workflow)
        self.assertFalse(identity.search(base + "multiarch-index.yml.evil@refs/heads/main"))
        for name in ("glm53-flash-offload", "sglang-exl3"):
            _, other = self.identity(f"ghcr.io/sybil-solutions/{name}@sha256:" + "a" * 64)
            self.assertFalse(other.search(base + "multiarch-index.yml@refs/heads/main"), name)

    def test_legacy_proof_comes_from_oci_after_repository_transfer(self):
        for namespace, expected in (("0xsero", True), ("sybil-solutions", False)):
            run = Mock()
            verify(f"ghcr.io/{namespace}/gateway@sha256:" + "a" * 64, run)
            self.assertEqual("--bundle-from-oci" in run.call_args.args[0], expected)

    def test_llamacpp_release_tags_and_master_pass_but_other_refs_do_not(self):
        _, identity = self.identity("ghcr.io/ggml-org/llama.cpp@sha256:" + "a" * 64)
        base = "https://github.com/ggml-org/llama.cpp/.github/workflows/docker.yml@"
        for ref in ["refs/heads/master", "refs/tags/b11146"]:
            self.assertTrue(identity.search(base + ref), ref)
        for ref in ["refs/heads/main", "refs/heads/feature", "refs/tags/b11146-evil", "refs/tags/v1", "refs/heads/master/x"]:
            self.assertFalse(identity.search(base + ref), ref)

    def test_official_vllm_rocm_is_approved_by_image_name(self):
        # images() strips the tag before verify(). A tag left on is not its own approval.
        run = Mock(side_effect=AssertionError("network accessed"))
        with patch("image_trust.published", return_value=True) as served:
            verify("vllm/vllm-openai-rocm@sha256:" + "a" * 64, run)
        run.assert_not_called()
        served.assert_called_once_with("vllm/vllm-openai-rocm@sha256:" + "a" * 64)
        for image in (
            "vllm/vllm-openai-rocm:v0.31.0@sha256:" + "a" * 64,
            "vllm/vllm-openai-rocm:v0.31.0-base@sha256:" + "a" * 64,
            "vllm/vllm-openai-rocm:latest",
            "vllm/vllm-openai-rocm:latest-base",
        ):
            with self.subTest(image=image), self.assertRaises(ValueError):
                verify(image, run)

    def test_an_official_image_must_be_a_digest_its_repository_serves(self):
        run = Mock(side_effect=AssertionError("no attestation is asked of an official image"))
        for name in sorted(OFFICIAL):
            image = f"{name}@sha256:" + "a" * 64
            with self.subTest(name=name):
                with patch("image_trust.published", return_value=True):
                    verify(image, run)
                with patch("image_trust.published", return_value=False), self.assertRaisesRegex(ValueError, "would not pull"):
                    verify(image, run)
                # a registry that cannot be reached is not a pass
                with patch("image_trust.published", side_effect=urllib.error.URLError("down")), self.assertRaises(urllib.error.URLError):
                    verify(image, run)
        self.assertFalse(set(OFFICIAL) & set(BUILDERS))

    def registry(self, answers):
        """A registry that answers each request in turn; `asked` holds the requests."""
        asked, answers = [], list(answers)
        def urlopen(request, timeout=None):
            asked.append(request)
            status, headers, body = answers.pop(0)
            if status >= 400:
                raise urllib.error.HTTPError(request.full_url, status, "", headers, None)
            response = MagicMock(status=status, headers=headers)
            response.read.return_value = body
            response.__enter__.return_value = response
            return response
        return urlopen, asked

    def test_published_asks_the_images_own_registry_for_the_digest(self):
        digest = "sha256:" + "a" * 64
        challenge = {"WWW-Authenticate": 'Bearer realm="https://auth.docker.io/token",service="registry.docker.io",scope="repository:vllm/vllm-openai:pull"'}
        urlopen, asked = self.registry([(401, challenge, b""), (200, {}, b'{"token": "t"}'), (200, {}, b"")])
        self.assertTrue(published("vllm/vllm-openai@" + digest, urlopen))
        self.assertEqual([r.full_url for r in asked], [
            "https://registry-1.docker.io/v2/vllm/vllm-openai/manifests/" + digest,
            "https://auth.docker.io/token?service=registry.docker.io&scope=repository%3Avllm%2Fvllm-openai%3Apull",
            "https://registry-1.docker.io/v2/vllm/vllm-openai/manifests/" + digest])
        self.assertEqual([r.get_method() for r in asked], ["HEAD", "GET", "HEAD"])
        self.assertEqual(asked[2].get_header("Authorization"), "Bearer t")

        urlopen, asked = self.registry([(200, {}, b"")])
        self.assertTrue(published("ghcr.io/theroyallab/tabbyapi@" + digest, urlopen))
        self.assertEqual(asked[0].full_url, "https://ghcr.io/v2/theroyallab/tabbyapi/manifests/" + digest)

    def test_a_digest_the_repository_does_not_hold_is_not_published(self):
        digest = "sha256:" + "a" * 64
        challenge = {"WWW-Authenticate": 'Bearer realm="https://auth.docker.io/token",service="registry.docker.io"'}
        for last in (404, 401, 403):
            urlopen, _ = self.registry([(401, challenge, b""), (200, {}, b'{"token": "t"}'), (last, {}, b"")])
            self.assertFalse(published("vllm/vllm-openai@" + digest, urlopen), last)
        urlopen, _ = self.registry([(500, {}, b"")])
        with self.assertRaisesRegex(ValueError, "answered 500"):
            published("vllm/vllm-openai@" + digest, urlopen)
        urlopen, _ = self.registry([(401, {"WWW-Authenticate": 'Bearer realm="http://elsewhere/token"'}, b"")])
        with self.assertRaisesRegex(ValueError, "asks for a token"):
            published("vllm/vllm-openai@" + digest, urlopen)

    def test_contributor_engines_are_bound_to_their_own_workflow_and_branch(self):
        _, siphon = self.identity("ghcr.io/hxyulin/siphon-engine@sha256:" + "a" * 64)
        base = "https://github.com/hxyulin/siphon-engine/.github/workflows/image.yml@"
        for ref in ["refs/heads/main", "refs/tags/v0.3.1"]:
            self.assertTrue(siphon.search(base + ref), ref)
        for ref in ["refs/heads/feature", "refs/tags/v1-evil", "refs/tags/nightly", "refs/pull/3/merge"]:
            self.assertFalse(siphon.search(base + ref), ref)
        _, arcangel = self.identity("ghcr.io/itstxl/arcangel@sha256:" + "a" * 64)
        base = "https://github.com/itstxl/arcangel/.github/workflows/release-image.yml@"
        self.assertTrue(arcangel.search(base + "refs/heads/main"))
        for ref in ["refs/heads/nightly", "refs/tags/v1.0.0", "refs/heads/main2"]:
            self.assertFalse(arcangel.search(base + ref), ref)
        self.assertFalse(arcangel.search("https://github.com/itstxl/arcangel/.github/workflows/ci.yml@refs/heads/main"))

    def test_unapproved_or_mutable_images_fail_before_network(self):
        for image in ["ghcr.io/0xsero/gateway:latest", "evil/gateway@sha256:" + "a" * 64]:
            with self.subTest(image=image), self.assertRaises(ValueError):
                verify(image, Mock(side_effect=AssertionError("network accessed")))

    def test_verification_failure_is_fatal(self):
        for error in [subprocess.CalledProcessError(1, "gh"), subprocess.TimeoutExpired("gh", 120)]:
            with self.subTest(error=error), self.assertRaises(type(error)):
                verify("ghcr.io/0xsero/gateway@sha256:" + "a" * 64, Mock(side_effect=error))


if __name__ == "__main__":
    unittest.main()
