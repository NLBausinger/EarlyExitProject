"""Optional, checkpoint-independent caches for frozen evaluation features."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json

import numpy as np

from utils.experiment_refs import collect_batch, replay_pooled
from utils.experiment_state import digest, directory_lock, write_json


def prefetched(loader, enabled):
    if not enabled:
        yield from loader
        return
    iterator = iter(loader)
    with ThreadPoolExecutor(max_workers=1) as pool:
        next_batch = pool.submit(next, iterator, None)
        while True:
            data = next_batch.result()
            if data is None:
                break
            next_batch = pool.submit(next, iterator, None)
            yield data


def evaluation_batches(model, device, loader, dataset, *, want_features, want_logits,
                       prefetch, cache_root=None, identity=None):
    if cache_root is None:
        for data in prefetched(loader, prefetch):
            yield collect_batch(model, device, data, want_features=want_features,
                                want_logits=want_logits)
        return

    inputs = {**identity, "ordered_inputs": dataset.identity, "samples": len(dataset),
              "dataset_source": dataset.variant.name, "batch_size": loader.batch_size}
    cache = cache_root / digest(inputs)[:32]
    finished = cache / "complete.json"
    guard = nullcontext() if finished.is_file() else directory_lock(cache)
    with guard:
        if finished.exists():
            print(f"    Reusing pooled inputs for {dataset.variant.name}", flush=True)
            entry = json.loads(finished.read_text(encoding="utf-8"))
            if digest(entry["inputs"]) != digest(inputs):
                raise ValueError(f"Frozen feature cache provenance mismatch: {cache}")
            flat = np.load(cache / "pooled.npy", mmap_mode="r", allow_pickle=False)
            final = np.load(cache / "final.npy", mmap_mode="r", allow_pickle=False)
            widths = entry["exit_widths"]
            if (flat.shape != (len(dataset), sum(widths)) or flat.dtype != np.float32
                    or final.shape != (len(dataset),) or final.dtype != np.uint8
                    or len(widths) != len(model.exit_ids)):
                raise ValueError(f"Frozen feature cache shape or type mismatch: {cache}")
            for start in range(0, len(dataset), loader.batch_size):
                stop = min(start + loader.batch_size, len(dataset))
                yield replay_pooled(
                    model, device, np.array(flat[start:stop], copy=True), widths,
                    dataset.labels[start:stop], np.arange(start, stop),
                    np.array(final[start:stop], copy=True),
                    want_features=want_features, want_logits=want_logits,
                )
            return

        pos = 0
        for data in prefetched(loader, prefetch):
            batch = collect_batch(model, device, data, want_features=True, want_logits=want_logits)
            if pos == 0:
                widths = [features.shape[1] for features in batch.features]
                flat = np.lib.format.open_memmap(
                    cache / "pooled.npy", mode="w+", dtype=np.float32,
                    shape=(len(dataset), sum(widths)),
                )
                final = np.lib.format.open_memmap(
                    cache / "final.npy", mode="w+", dtype=np.uint8, shape=(len(dataset),),
                )
            end = pos + len(batch.ids)
            if not np.array_equal(batch.ids, np.arange(pos, end)):
                raise ValueError("Can't cache frozen inputs with an unexpected sample order.")
            flat[pos:end] = np.concatenate(batch.features, axis=1)
            final[pos:end] = batch.final
            pos = end
            if not want_features:
                batch.features = None
            yield batch
        if pos != len(dataset):
            raise ValueError("Can't reuse a partial frozen feature cache.")
        flat.flush()
        final.flush()
        write_json(finished, {"inputs": inputs, "exit_widths": widths})

