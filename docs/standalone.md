# Local AI registry server

Extract the complete ZIP and open a terminal in `local-ai-server`. Use Node.js
22.18 or a newer release in the Node 22 series. No package install, GPU or
network connection is required to start the API.

```sh
node server.mjs
```

The server checks the files against `dist/release.json` before listening on
`127.0.0.1:8787`. Open the [release manifest](http://127.0.0.1:8787/api/v2/release.json)
or [ask for a 24 GB RTX 3090 recommendation](http://127.0.0.1:8787/api/v2/pick?gpu=RTX%203090&vram=24).
Use `node server.mjs --port 8800` to change the port. Stop with Ctrl+C.
The read-only API has no authentication. Leave the default loopback address
in place unless you intend to expose the catalog to other machines.

## Connect a client

Set `LOCAL_AI_REGISTRY=http://127.0.0.1:8787/api/v2/release.json` in the
environment of the Local AI app or service before starting it. Both bundled
SDKs also accept that URL. Keep the explicit URL for offline use because
their default points to the upstream release.

From a second terminal in the extracted folder, try JavaScript

```sh
node --input-type=module -e 'import { catalog, pick } from "./sdk/js/index.js"; const c = await catalog("http://127.0.0.1:8787/api/v2/release.json"); console.log((await pick({ gpu: "RTX 3090", vram: 24 }, c))?.key)'
```

Or use Python

```python
import sys
sys.path.insert(0, "sdk/python")
from local_ai_registry import catalog, pick
c = catalog("http://127.0.0.1:8787/api/v2/release.json")
print(pick("RTX 3090", vram=24, cat=c)["key"])
```

The ZIP contains the API, catalog, hardware records, plugin exports and SDKs.
Inference requires separate model weights and engine images. For a new release,
verify and extract a fresh ZIP into another directory. Stop the old process
and start the new one. Keep the previous directory for rollback.
See the [release guide](https://github.com/sybil-solutions/local-ai-registry/blob/main/docs/releases.md)
for artifact verification, data-only snapshots and building from source.
