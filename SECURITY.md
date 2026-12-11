# Container image admission

CI verifies every newly introduced image reference in engine profiles, launch
profiles, and the plugin export against its parent/base revision. A new image
must be pinned as `name@sha256:<digest>` (a tag in `name:tag@sha256:…` is
ignored, and a tag alone is refused) and its name must be admitted in
`lab/image_trust.py`. Verification failures, missing attestations, a registry
that cannot be reached and timeouts all fail the required `verify` check.

## Which engines are admitted

Any engine is, whoever wrote it, when its image pulls and can be traced to who
built it. There are two ways to show that:

- **A build attestation** (`BUILDERS`). The image is built by a workflow in a
  public repository, on a GitHub-hosted runner, and attested with
  `actions/attest-build-provenance`. The entry names the repository, the
  workflow file and the branch or release tags, and CI runs
  `gh attestation verify` on each new digest with exactly that identity. This
  is the path for an engine a contributor wrote: Siphon and ArcAngel are in
  this way, next to llama.cpp and the registry's own images.
- **The project's own image** (`OFFICIAL`). An engine project that publishes
  its image with no attestation (vLLM pushes `vllm/vllm-openai` from Buildkite)
  is admitted by image name, when that namespace is the project's own: its
  Docker Hub organisation, or its GitHub organisation on `ghcr.io`. CI asks
  the image's registry for each new digest under that name. A digest the
  repository does not hold is refused, so the pin pulls and only the project
  can have pushed it.

A repackaged build of somebody else's engine, pushed to a personal namespace
from a laptop, has neither. Build it with an attesting workflow in a public
repository and it qualifies.

To have an engine admitted, open an issue with the image name, its repository
and the workflow that builds it. A pull request cannot admit its own builder,
because that list decides which images people's machines pull and run. A
maintainer reads the repository, the workflow (its triggers, runner and
permissions) and the Dockerfile, then adds the entry in a pull request of its
own.

The org gateway may also come from `multiarch-index.yml` on main, which only
indexes two `release-image.yml`-attested platform images and adds no layers.

This gate establishes build identity, not that the source is harmless. Review
Dockerfiles, dependencies, runtime downloads, mounts, devices, capabilities,
network access and entrypoints before accepting an image or launch change.
Attestation alone is not a runtime or hardware acceptance test. Changes to this
gate and its workflow require the same security review as builder changes.

Existing exact image pins are grandfathered, not retroactively verified. The
2026-09-29 audit of the ten plugin image digests verified five through GitHub
attestations; five could not be verified through their expected publishers.
Those images remain compatibility exceptions until rebuilt and hardware-tested.
The gateway and some other verified images were built on feature branches;
new digests must instead use the approved default branch. Do not describe the
catalog as fully attested, sandboxed, or free from malicious code.

Digest pinning prevents a moved tag from replacing an image. It does not stop a
running container from changing its writable layer or downloading code. Runtime
restrictions belong to the consuming controller/plugin and must be tested per
engine. In particular, model engines still need further nonroot, read-only root
filesystem and outbound-network compatibility testing.
