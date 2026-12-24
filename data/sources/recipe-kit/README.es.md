# Entregas del recipe kit

Ejecuciones medidas hechas con el [recipe kit](https://github.com/sybil-solutions/local-ai-recipe-kit): un JSON por ejecución (`schema: local-ai-recipe-kit/submission/v1`), construido por el `tools/make_submission.py` del kit y comprobado por su `tools/validate.py`. Cada archivo guarda la sonda de la máquina, el lanzamiento exacto (imagen fijada por digest, argv, env), el resultado de calidad del panel de referencia, la barrida de velocidad de protocolo fijo y, donde corrió `memwatch.sh`, las necesidades de memoria medidas (`needs_measured`).

Estas son evidencias de apoyo. Un archivo aquí no es una receta y no ha pasado las seis puertas de laboratorio del registro; una receta solo existe cuando `lab/lab.py try` pasa en la tarjeta.

## Disposición

`<card id>/<YYYY-MM-DD>-<handle>[-<config>].json`. Añade archivos nuevos en el mismo pull request que la receta que apoyan, o por separado para una ejecución medida que no produjo receta. `validate.py` necesita el panel y la barrida de velocidad, así que una ejecución que nunca llegó tan lejos se reporta en el issue de la bounty (o un issue nuevo) con su salida de `probe.py` en su lugar.

## Archivos

Movidos sin cambio del directorio `submissions/` del kit (commit del kit `ef9782c`); el kit ya no guarda entregas.

| archivo | objetivo | config | top-1 | KL medio | C1 decode tok/s | prefill 32k tok/s | añadido en el kit |
|---|---|---|---|---|---|---|---|
| `rtx-3090-24gb/2026-09-29-0xSero.json` | qwen3.8-flash-next-offload | sglang-exl3-flashnext, 1x RTX 3090 | 0.9913 | 0.00092 | 63.0 | 2837 | `6de59dd` (entrega de referencia) |
| `2x-r9700-32gb/2026-09-29-benstadin-bprime.json` | qwen3.8-flash-next-offload | vLLM MXFP4, TP 2, perfil B', BF16 KV | 0.9700 | 0.01470 | 115.0 | 3983 | `ef883d2` (kit #1) |
| `2x-r9700-32gb/2026-09-29-benstadin-bprime-fp8.json` | qwen3.8-flash-next-offload | como arriba, FP8 KV | 0.9687 | 0.01502 | 123.4 | 4397 | `ef883d2` (kit #1) |
| `2x-r9700-32gb/2026-09-29-benstadin-m2.json` | qwen3.8-flash-next-offload | vLLM MXFP4, TP 2, perfil M2, BF16 KV | 0.9700 | 0.01470 | 104.0 | 3826 | `ef883d2` (kit #1) |
| `2x-r9700-32gb/2026-09-29-benstadin-m2-fp8.json` | qwen3.8-flash-next-offload | como arriba, FP8 KV | 0.9687 | 0.01502 | 121.0 | 4180 | `ef883d2` (kit #1) |

Los números se copiaron de los archivos (medianas de la barrida). El archivo 3090 no tiene `needs_measured`. Es historia independiente, no la prueba de la receta actual `rtx-3090-24gb/qwen3.8-flash-next.sglang.200k`: corrió la imagen `sglang-exl3-flashnext@sha256:95b1a85d…`, el lanzamiento de la receta fija `@sha256:ce47df25…`, y la prueba de la receta es su propia corrida de seis puertas. El registro aún no tiene tarjeta ni receta 2x R9700.