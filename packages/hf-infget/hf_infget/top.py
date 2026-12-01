"""Read public Hub download rankings and compare them with the packaged catalog."""
from datetime import UTC, datetime
import re

from inference_client import Fault


def ranked_hub_models(*, extra_fields=(), model_filter=None):
    from httpx import HTTPError
    from huggingface_hub import HfApi

    api = HfApi(endpoint="https://huggingface.co", token=False)
    try:
        # The SDK follows pagination lazily. Leave ties at the cutoff visible
        # so that the choice of repositories is independent of Hub tie order.
        filters = {"filter": model_filter} if model_filter else {}
        yield from api.list_models(sort="downloads", **filters,
                                   expand=["downloads", "sha", "pipeline_tag", *extra_fields])
    except (HTTPError, OSError) as error:
        raise Fault("HUB_UNAVAILABLE", "Could not retrieve the public Hugging Face model ranking", True) from error


def select_ranked(models, limit):
    if type(limit) is not int or limit < 1:
        raise Fault("PROTOCOL_ERROR", "--limit must be a positive integer")
    selected = []
    seen = set()
    previous = None
    for model in models:
        count = model.downloads
        if type(count) is not int or count < 0:
            raise Fault("HUB_METADATA_ERROR", "A ranked model has an invalid download count")
        if previous is not None and count > previous:
            raise Fault("HUB_RANKING_CHANGED", "Download counts changed during ranking. Repeat the lookup.", True)
        if len(selected) >= limit and count < previous:
            break
        if (not isinstance(model.id, str) or not model.id or not isinstance(model.sha, str)
                or not re.fullmatch(r"[a-f0-9]{40}", model.sha)):
            raise Fault("HUB_METADATA_ERROR", "A ranked model is missing its repository ID or immutable revision")
        if model.id in seen:
            raise Fault("HUB_RANKING_CHANGED", "A repository appeared twice during ranking. Repeat the lookup.", True)
        seen.add(model.id)
        selected.append(model)
        previous = count

    return sorted(selected, key=lambda m: (-m.downloads, m.id))[:limit]


def top_models(limit, catalog):
    if type(limit) is not int or limit < 1:
        raise Fault("PROTOCOL_ERROR", "--limit must be a positive integer")
    pins = {}
    for entry in catalog:
        pins.setdefault(entry["repository"], []).append(entry)
    rows = []
    for rank, model in enumerate(select_ranked(ranked_hub_models(), limit), start=1):
        candidates = pins.get(model.id, [])
        exact = [entry for entry in candidates if entry["revision"] == model.sha]
        if exact:
            coverage = "exact_catalog_match"
        elif candidates:
            coverage = "different_catalog_revision"
        else:
            coverage = "unqualified"
        rows.append({
            "rank": rank, "repository": model.id, "revision": model.sha,
            "downloads": model.downloads, "pipeline_tag": model.pipeline_tag,
            "coverage": coverage,
            "catalog": [{key: entry[key] for key in ("revision", "recipe_id", "task", "target", "name")}
                        for entry in (exact or candidates)],
        })
    return {
        "observed_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "metric": "downloads_last_30_days", "source": "https://huggingface.co/models?sort=downloads",
        "models": rows,
    }
