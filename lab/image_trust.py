#!/usr/bin/env python3
"""Verify newly introduced image digests; existing pins are not retroactively trusted.

Any engine may be admitted. Its image has to pull, and has to be traceable to who built it:
  BUILDERS  an image with a GitHub build attestation, from a public repository's workflow on a hosted runner
  OFFICIAL  the engine project's own image where it publishes none; the digest must exist in that repository"""
import argparse
import json
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request

# image -> (repo, workflow, source ref as a regex). llama.cpp publishes its release images (server-cuda12-bNNNN) from the
# release tag, and its nightly images from master; both are the upstream docker.yml on the upstream repo.
BUILDERS = {
    "ghcr.io/0xsero/exl3xpu": ("0xSero/exl3xpu", "release-image.yml", "refs/heads/main"),
    "ghcr.io/ggml-org/llama.cpp": ("ggml-org/llama.cpp", "docker.yml", "refs/(?:heads/master|tags/b[0-9]+)"),
    **{f"ghcr.io/0xsero/{name}": ("0xSero/local-ai-images", "release-image.yml", "refs/heads/main")
       for name in ("deepseek-v4.1-flash-spark", "dsv41-flash-offload", "gateway", "glm53-flash-offload", "sglang-exl3", "sglang-exl3-flashnext", "sglang-exl3-xpu-flashnext", "step-5-preview-spark", "tabbyapi-exl3")},
}
# Engines written by contributors, built in the open by their own repository's workflow. Read on 2026-12-06: both
# repositories are public, both workflows run on GitHub-hosted runners from a push or a manual run (no
# pull_request_target), build the repository's Dockerfile and attest the digest. ArcAngel's nightly branch is left out.
BUILDERS["ghcr.io/hxyulin/siphon-engine"] = ("hxyulin/siphon-engine", "image.yml", r"refs/(?:heads/main|tags/v[0-9][0-9.]*)")
BUILDERS["ghcr.io/itstxl/arcangel"] = ("itstxl/arcangel", "release-image.yml", "refs/heads/main")
# Org successors must be built by the canonical publisher. Historical namespaces retain
# their original certificate identities; repository redirects do not rewrite signatures.
BUILDERS.update({f"ghcr.io/sybil-solutions/{name}":
    ("sybil-solutions/local-ai-images", "release-image.yml", "refs/heads/main")
    for name in ("deepseek-v4.1-flash-spark", "dsv41-flash-offload", "exl3-rdna4", "exl3xpu", "gateway",
                 "glm53-b70-expert-server", "glm53-flash-offload", "llamacpp-bonsai", "sglang-exl3", "sglang-exl3-flashnext", "sglang-exl3-flashnext-multiarch",
                 "sglang-exl3-xpu-flashnext", "tabbyapi-exl3", "vllm-moet-dsv41", "vllm-dsv41-h200", "inkling2-exl3", "sglang-xpu-inkling2", "llamacpp-vulkan-qwen4-b390", "pico-dgx-ds4-spark")})
# The gateway also ships as a multi-arch index. multiarch-index.yml (main only) adds no layers: it checks that both
# platform images carry a release-image.yml attestation, then points an index at those two digests.
BUILDERS["ghcr.io/sybil-solutions/gateway"] = (
    "sybil-solutions/local-ai-images", ("release-image.yml", "multiarch-index.yml"), "refs/heads/main")
# An engine project's own image, published with no GitHub Actions provenance (vLLM pushes from Buildkite, and
# gh attestation verify returns 404). Approval is the image name: the namespace belongs to the project, so a digest
# the registry serves under that name is one the project pushed, and `published` checks exactly that. The tag is
# stripped before this check, and a digest pin is still required.
# https://github.com/sybil-solutions/local-ai-registry/issues/297
OFFICIAL = {
    "ghcr.io/lemonade-sdk/lemonade-server",  # Lemonade's own package, under its GitHub organisation
    "ghcr.io/theroyallab/tabbyapi",          # TabbyAPI's own package, under its GitHub organisation
    "intel/llm-scaler-vllm",                 # Intel, a Docker Hub verified publisher
    "lmsysorg/sglang",                       # SGLang's Docker Hub organisation (sponsored open source)
    "lmsysorg/sglang-rocm",
    "vllm/vllm-openai",                      # vLLM's Docker Hub organisation (sponsored open source), named in its docs
    "vllm/vllm-openai-rocm",
}
MANIFESTS = ", ".join(f"application/vnd.{kind}+json" for kind in (
    "oci.image.index.v1", "docker.distribution.manifest.list.v2", "oci.image.manifest.v1", "docker.distribution.manifest.v2"))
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


def verify(image, run=subprocess.run):
    match = re.fullmatch(r"([^@]+)@sha256:[0-9a-f]{64}", image)
    if not match or (match[1] not in BUILDERS and match[1] not in OFFICIAL):
        raise ValueError(f"No approved pinned builder for {image}; publish through an approved workflow")
    if match[1] in OFFICIAL:
        if not published(image):
            raise ValueError(f"{match[1]} does not publish {image.split('@')[1]}: the pin would not pull")
        return
    repo, workflow, ref = BUILDERS[match[1]]
    workflows = "|".join(map(re.escape, (workflow,) if isinstance(workflow, str) else workflow))
    identity = f"^https://github.com/{re.escape(repo)}/\\.github/workflows/(?:{workflows})@{ref}$"
    run(["gh", "attestation", "verify", "oci://" + image, "--repo", repo,
         *(["--bundle-from-oci"] if match[1].startswith("ghcr.io/0xsero/") else []),
         "--cert-identity-regex", identity, "--deny-self-hosted-runners"],
        check=True, timeout=120)


def published(image, urlopen=urllib.request.urlopen):
    """True when the image's registry serves this digest under this name, so the pin pulls and the owner of the
    name pushed it. A HEAD request with an anonymous pull token; a registry that cannot be reached raises."""
    name, digest = image.split("@")
    host, _, repo = name.partition("/")
    if "." not in host and ":" not in host:  # Docker Hub
        host, repo = "registry-1.docker.io", name if "/" in name else f"library/{name}"
    url = f"https://{host}/v2/{repo}/manifests/{digest}"

    def head(token=None):
        headers = {"Accept": MANIFESTS, "User-Agent": "local-ai-lab", **({"Authorization": f"Bearer {token}"} if token else {})}
        try:
            with urlopen(urllib.request.Request(url, method="HEAD", headers=headers), timeout=60) as response:
                return response.status, response.headers
        except urllib.error.HTTPError as error:
            return error.code, error.headers
    status, headers = head()
    if status == 401:
        ask = dict(re.findall(r'(\w+)="([^"]*)"', headers.get("WWW-Authenticate") or ""))
        realm = ask.get("realm", "")
        if not realm.startswith("https://"):
            raise ValueError(f"{host} asks for a token from {realm or 'nowhere'}")
        query = urllib.parse.urlencode({"service": ask.get("service", ""), "scope": ask.get("scope") or f"repository:{repo}:pull"})
        with urlopen(urllib.request.Request(f"{realm}?{query}", headers={"User-Agent": "local-ai-lab"}), timeout=60) as response:
            answer = json.load(response)
        status, headers = head(answer.get("token") or answer.get("access_token"))
    if status == 200:
        return True
    if status in (401, 403, 404):  # no such digest in this repository, or a repository that is not public
        return False
    raise ValueError(f"{host} answered {status} for {image}")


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
