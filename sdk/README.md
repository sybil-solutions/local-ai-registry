# sdk

Two dependency-free clients find the card a GPU name belongs to and print the steps that run its recipe.
The SDKs and desktop app follow the same [release manifest](https://raw.githubusercontent.com/sybil-solutions/local-ai-registry/main/dist/release.json).
They check the catalog against the manifest before use. The SDKs recheck after five minutes and retry failed downloads on the next call.

For a private server, pass its `/api/v2/release.json` URL to `catalog()` and pass the result to `pick` as
the second argument in JS or as `cat=` in Python. A direct catalog URL, including
`https://local.sybilsolutions.ai/api/v2/catalog.json`, keeps the legacy behavior without manifest verification.
Each downloaded catalog is a snapshot. Call `catalog()` again to check for updates after the cache expires.

**JavaScript** (`sdk/js`, Node 18+, Deno, Bun, browsers; the website uses it too):

```js
import { pick, command } from "@sybilsolutions/local-ai";
const r = await pick({ gpu: "NVIDIA GeForce RTX 4090", vram: 24 });   // or { all: true } for the top three
console.log(command(r));
```

**Python** (`sdk/python`, 3.9+, standard library):

```python
from local_ai_registry import pick, command
print(command(pick("NVIDIA GeForce RTX 4090", vram=24)))
```

or straight from a shell: `python3 sdk/python/local_ai_registry.py "RTX 4090" 24`.

| Function | Returns |
|---|---|
| `catalog()` | The whole catalog: cards with their picks, recipes with rendered launches, models |
| `detect(catalog, gpu, vram)` | The card id for a GPU name as nvidia-smi, amd-smi or lspci prints it |
| `pick(gpu, vram, all)` | The recommended recipe, or the card's top three |
| `steps(recipe)` | Download the weights, write the config, start the container: title and code each |
| `command(recipe)` | The same steps as one shell script |
