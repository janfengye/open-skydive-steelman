from collections.abc import Callable

from dexter_client import (
    ApiError,
    Discovery,
    ModelInfo,
    ModelState,
    ServerAddress,
    discover,
    hosted_models,
)

OFF_TEXT = "Dexter is off because DEXTER_SERVER_URL is not set. The agent clicks by pixel."
BY_PIXEL_UNTIL = "The agent clicks by pixel until"

ListModels = Callable[[ServerAddress], list[ModelInfo]]
Find = Callable[[str, str | None], Discovery]


def check_dexter(
    address: ServerAddress | None,
    *,
    list_models: ListModels = hosted_models,
    find: Find = discover,
) -> str | None:
    if address is None:
        return OFF_TEXT
    if address.hosted:
        return check_hosted(address, list_models)
    found = find(address.url, address.key)
    if found.found:
        return None
    return f"Dexter does not answer at {address.url}: {found.detail}. {BY_PIXEL_UNTIL} it does."


def check_hosted(address: ServerAddress, list_models: ListModels) -> str | None:
    try:
        models = list_models(address)
    except ApiError as error:
        return f"Dexter at {address.url} is unavailable: {error}. {BY_PIXEL_UNTIL} it answers."
    default = next((model for model in models if model.default), None)
    if default is None:
        return f"Dexter at {address.url} names no default model. {BY_PIXEL_UNTIL} it does."
    if default.state is ModelState.READY:
        return None
    wait = "" if default.ready_in_s is None else f", ready in about {default.ready_in_s} s"
    return f"Dexter is {default.state.value}{wait}. {BY_PIXEL_UNTIL} then."
