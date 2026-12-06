#!/usr/bin/env python3
"""Verify newly introduced image digests; existing pins are not retroactively trusted."""
import argparse
import json
import re
import subprocess

# image -> (repo, workflow, source ref as a regex). llama.cpp publishes its release images (server-cuda12-bNNNN) from the
# release tag, and its nightly images from master; both are the upstream docker.yml on the upstream repo.
BUILDERS = {
    "ghcr.io/0xsero/exl3xpu": ("0xSero/exl3xpu", "release-image.yml", "refs/heads/main"),
    "ghcr.io/ggml-org/llama.cpp": ("ggml-org/llama.cpp", "docker.yml", "refs/(?:heads/master|tags/b[0-9]+)"),
    **{f"ghcr.io/0xsero/{name}": ("0xSero/local-ai-images", "release-image.yml", "refs/heads/main")
       for name in ("deepseek-v4.1-flash-spark", "dsv41-flash-offload", "gateway", "glm53-flash-offload", "sglang-exl3", "sglang-exl3-flashnext", "sglang-exl3-xpu-flashnext", "step-5-preview-spark", "tabbyapi-exl3")},
}
# Org successors must be built by the canonical publisher. Historical namespaces retain
# their original certificate identities; repository redirects do not rewrite signatures.
BUILDERS.update({f"ghcr.io/sybil-solutions/{name}":
    ("sybil-solutions/local-ai-images", "release-image.yml", "refs/heads/main")
    for name in ("deepseek-v4.1-flash-spark", "dsv41-flash-offload", "exl3-rdna4", "exl3xpu", "gateway",
                 "glm53-b70-expert-server", "glm53-flash-offload", "llamacpp-bonsai", "sglang-exl3", "sglang-exl3-flashnext", "sglang-exl3-flashnext-multiarch",
                 "sglang-exl3-xpu-flashnext", "tabbyapi-exl3", "vllm-moet-dsv41", "vllm-dsv41-h200", "inkling2-exl3", "sglang-xpu-inkling2", "llamacpp-vulkan-qwen4-b390")})
# The gateway also ships as a multi-arch index. multiarch-index.yml (main only) adds no layers: it checks that both
# platform images carry a release-image.yml attestation, then points an index at those two digests.
BUILDERS["ghcr.io/sybil-solutions/gateway"] = (
    "sybil-solutions/local-ai-images", ("release-image.yml", "multiarch-index.yml"), "refs/heads/main")
# Official Docker Hub images with no GitHub Actions provenance. vLLM pushes
# vllm/vllm-openai-rocm from Buildkite, and gh attestation verify returns 404.
# Approval is the image name. The tag is stripped before this check, and a
# digest pin is still required. https://github.com/sybil-solutions/local-ai-registry/issues/297
# lmsysorg/sglang (SGLang's own Docker Hub release, e.g. the inkling-2-mini tag) has no attestation either.
OFFICIAL = {
    "lmsysorg/sglang",
    "vllm/vllm-openai-rocm",
}
PATHS = ["registry/engines", "registry/launches", "plugin/v2/recipes.json", "plugin/v3/recipes.json"]


def git(*args):
    return subprocess.check_output(["git", *args], text=True, encoding="utf-8")


def images(ref):
    found = set()
    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "image" and isinstance(child, str):
                    found.add(re.sub(r":[^/@]+(?=@sha256:)", "", child))
                else:
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    for path in git("ls-tree", "-r", "--name-only", ref, "--", *PATHS).splitlines():
        if path.endswith(".json"):
            visit(json.loads(git("show", f"{ref}:{path}")))
    return found


def admitted(image):
    """True when the image is pinned by digest and named by an approved builder: what `lab.py try` asks before a run.
    The attestation itself is verified in CI (`verify`)."""
    match = re.fullmatch(r"([^@]+)@sha256:[0-9a-f]{64}", re.sub(r":[^/@]+(?=@sha256:)", "", image or ""))
    return bool(match) and (match[1] in BUILDERS or match[1] in OFFICIAL)


def verify(image, run=subprocess.run):
    match = re.fullmatch(r"([^@]+)@sha256:[0-9a-f]{64}", image)
    if not match or (match[1] not in BUILDERS and match[1] not in OFFICIAL):
        raise ValueError(f"No approved pinned builder for {image}; publish through an approved workflow")
    if match[1] in OFFICIAL:
        return
    repo, workflow, ref = BUILDERS[match[1]]
    workflows = "|".join(map(re.escape, (workflow,) if isinstance(workflow, str) else workflow))
    identity = f"^https://github.com/{re.escape(repo)}/\\.github/workflows/(?:{workflows})@{ref}$"
    run(["gh", "attestation", "verify", "oci://" + image, "--repo", repo,
         *(["--bundle-from-oci"] if match[1].startswith("ghcr.io/0xsero/") else []),
         "--cert-identity-regex", identity, "--deny-self-hosted-runners"],
        check=True, timeout=120)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", default="HEAD")
    args = parser.parse_args()
    # A missing base must fail closed, not silently grandfather new images.
    added = images(args.head) - images(args.base)
    for image in sorted(added):
        verify(image)
    print(f"Image trust: verified {len(added)} new image(s); unchanged pins are grandfathered")


if __name__ == "__main__":
    main()
