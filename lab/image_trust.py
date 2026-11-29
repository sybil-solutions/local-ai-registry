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
    # ArcAngel (a SYCL engine for Inkling 2 Mini on Xe2), published from its own main by GitHub-hosted runners
    "ghcr.io/itstxl/arcangel": ("itstxl/arcangel", "release-image.yml", "refs/heads/main"),
    **{f"ghcr.io/0xsero/{name}": ("0xSero/local-ai-images", "release-image.yml", "refs/heads/main")
       for name in ("deepseek-v4.1-flash-spark", "dsv41-flash-offload", "gateway", "glm53-flash-offload", "sglang-exl3", "sglang-exl3-flashnext", "sglang-exl3-xpu-flashnext", "step-5-preview-spark", "tabbyapi-exl3")},
}
# Org successors must be built by the canonical publisher. Historical namespaces retain
# their original certificate identities; repository redirects do not rewrite signatures.
BUILDERS.update({f"ghcr.io/sybil-solutions/{name}":
    ("sybil-solutions/local-ai-images", "release-image.yml", "refs/heads/main")
    for name in ("deepseek-v4.1-flash-spark", "dsv41-flash-offload", "exl3-rdna4", "exl3xpu", "gateway",
                 "glm53-b70-expert-server", "glm53-flash-offload", "llamacpp-bonsai", "sglang-exl3", "sglang-exl3-flashnext", "sglang-exl3-flashnext-multiarch",
                 "sglang-exl3-xpu-flashnext", "tabbyapi-exl3", "vllm-moet-dsv41", "vllm-dsv41-h200", "inkling2-exl3", "sglang-xpu-inkling2", "llamacpp-vulkan-qwen4-b390", "pico-dgx-ds4-spark", "vllm-nemochonk-sm12x", "vllm-moet-nemochonk", "vllm-nemochonk-spark", "vllm-ernie55-sm120", "vllm-ernie55-spark", "vllm-glm53-flash-sm120", "vllm-kimi-k31-b300")})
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


def documents(ref):
    """Read the exact tracked JSON blobs in two Git calls, regardless of recipe count."""
    entries = subprocess.check_output(["git", "ls-tree", "-rz", ref, "--", *PATHS], stderr=subprocess.PIPE)
    blobs = set()
    for entry in entries.split(b"\0"):
        if entry.endswith(b".json"):
            metadata, _ = entry.split(b"\t", 1)
            blobs.add(metadata.split()[2])
    if not blobs:
        return
    ids = sorted(blobs)
    batch = subprocess.check_output(["git", "cat-file", "--batch"], input=b"\n".join(ids) + b"\n")
    offset = 0
    for oid in ids:
        end = batch.index(b"\n", offset)
        name, kind, size = batch[offset:end].split()
        if name != oid or kind != b"blob":
            raise ValueError(f"Expected a JSON blob at {oid.decode()}")
        offset = end + 1 + int(size) + 1
        yield json.loads(batch[end + 1:offset - 1])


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
    for doc in documents(ref):
        visit(doc)
    return found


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
    try:
        added = images(args.head) - images(args.base)
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"Cannot compare image pins for {args.base} and {args.head}: {e}") from e
    for image in sorted(added):
        verify(image)
    print(f"Image trust: verified {len(added)} new image(s); unchanged pins are grandfathered")


if __name__ == "__main__":
    main()
