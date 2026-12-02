"""
JSON-driven populator for the LLM provider routers.

Each entry of `routers.json` is a router *role* (`text`, `grounding`, ...). Agents name the role
they run on (`agents.json` → `router`), so they never depend on which model a role resolves to.

Every value may be a `$NAME` token, resolved from the setting of that name in `settings.py`. The
shipped entries take their provider, endpoint and key from `$ROUTER_<ROLE>_PROVIDER`,
`$ROUTER_<ROLE>_API_BASE` and `$ROUTER_<ROLE>_API_KEY`, which default to `PROVIDER`,
`PROVIDER_API_BASE` and `PROVIDER_API_KEY`.

Roles that resolve to the same model on the same endpoint share one Router row, with the union of
their capabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, NonNegativeFloat
from sqlalchemy import Engine
from sqlmodel import Session, select

import settings
from database.populators.config import load_config
from database.provider.models import Router, check_router_rates
from database.provider.pricing import Rates

CONFIG_PATH = Path(__file__).parent / "routers.json"
"""The router roles to seed.

Expected structure:
{
  "routers": [
    {
      "role": "grounding",  // unique; agents reference it
      "model_name": "$PROVIDER_GROUNDING_MODEL" | "literal-model-name",
      "provider_type": "$ROUTER_GROUNDING_PROVIDER" | "openrouter" | "openai" | "vllm",
      "api_endpoint": "$ROUTER_GROUNDING_API_BASE" | "http://localhost:8000/v1",
      "api_key": "$ROUTER_GROUNDING_API_KEY" | "literal-api-key",
      "capabilities": ["TEXT", "VISION"],  // optional, defaults to ["TEXT"]
      "vision_backbone": "QWEN3.5",  // optional, defaults to OTHER for vision routers
      "input_rate": 0.2,  // optional router rates, in dollars per million tokens:
      "output_rate": 0.6  // set both or neither, never on an openrouter role
    }
  ]
}
"""


@dataclass
class RouterSpec:
    """A router role from `routers.json`, with every token resolved."""

    roles: list[str]
    model_name: str
    api_endpoint: str
    api_key: str
    provider_type: Router.Provider
    capabilities: list[Router.Capability] = field(
        default_factory=lambda: [Router.Capability.TEXT]
    )
    vision_backbone: Router.VisionBackbone | None = None
    rates: Rates | None = None
    """Router rates, or None to price the router from its provider's catalogue."""


def _resolve_token(value: str | None) -> str:
    """
    Resolve a `$NAME` token to the setting of that name, otherwise return the literal.
    """
    if not value:
        return ""
    if not value.startswith("$"):
        return value
    resolved = getattr(settings, value[1:], None)
    if not isinstance(resolved, str):
        raise ValueError(f"[populate_routers] Unknown setting token '{value}'.")  # noqa: TRY004
    return resolved


def _resolve_provider_type(name: str) -> Router.Provider:
    """Resolve a provider name (`openrouter`, `openai`, `vllm`), case-insensitively."""
    try:
        return Router.Provider(name.strip().lower())
    except ValueError as e:
        allowed = ", ".join(p.value for p in Router.Provider)
        raise ValueError(f"Unknown provider '{name}'. Use one of: {allowed}.") from e


def _resolve_capabilities(values: list[str] | None) -> list[Router.Capability]:
    """Resolve configured capability names, defaulting to text-only."""
    if not values:
        return [Router.Capability.TEXT]

    capabilities: list[Router.Capability] = []
    for value in values:
        try:
            capability = Router.Capability(value.upper())
        except ValueError as e:
            raise ValueError(f"Unknown router capability '{value}'.") from e
        if capability not in capabilities:
            capabilities.append(capability)
    return capabilities


def _resolve_vision_backbone(name: str | None) -> Router.VisionBackbone | None:
    """Resolve a vision backbone by value (`QWEN2.5`) or by name (`QWEN2_5`)."""
    if not name:
        return None
    normalized = name.strip().upper()
    for backbone in Router.VisionBackbone:
        if normalized in (backbone.value, backbone.name):
            return backbone
    allowed = ", ".join(b.value for b in Router.VisionBackbone)
    raise ValueError(f"Unknown vision backbone '{name}'. Use one of: {allowed}.")


def _resolve_spec(item: dict[str, Any]) -> RouterSpec:
    """Resolve one `routers.json` entry into a RouterSpec."""
    role = str(item["role"]).lower()

    def required(key: str) -> str:
        value = _resolve_token(item.get(key))
        if not value:
            raise ValueError(
                f"[populate_routers] Router role '{role}' has no {key}: set the variable "
                f"behind '{item.get(key)}' in .env."
            )
        return value

    provider_type = _resolve_provider_type(required("provider_type"))
    return RouterSpec(
        roles=[role],
        model_name=required("model_name"),
        api_endpoint=required("api_endpoint"),
        api_key=_resolve_token(item.get("api_key")),
        provider_type=provider_type,
        capabilities=_resolve_capabilities(item.get("capabilities")),
        vision_backbone=_resolve_vision_backbone(
            _resolve_token(item.get("vision_backbone"))
        ),
        rates=_resolve_rates(role, item, provider_type),
    )


class _SeedRates(BaseModel, strict=True):
    """A role's optional router rates: plain JSON numbers, in dollars per million tokens."""

    input_rate: NonNegativeFloat | None = None
    output_rate: NonNegativeFloat | None = None


def _resolve_rates(
    role: str, item: dict[str, Any], provider_type: Router.Provider
) -> Rates | None:
    """Resolve a role's router rates, set together or not at all, and only on a
    provider without a catalogue."""
    try:
        seed = _SeedRates.model_validate(item)
        check_router_rates(provider_type, seed.input_rate, seed.output_rate)
    except ValueError as e:  # pydantic's ValidationError is a ValueError
        raise ValueError(
            f"[populate_routers] Router role '{role}' has invalid router rates: {e}"
        ) from e
    if seed.input_rate is None or seed.output_rate is None:
        return None
    return seed.input_rate, seed.output_rate


def _merge(into: RouterSpec, other: RouterSpec) -> None:
    """Fold a role that resolves to the same model and endpoint into an existing spec."""
    if (into.provider_type, into.api_key) != (other.provider_type, other.api_key):
        raise ValueError(
            f"[populate_routers] Router roles {into.roles} and {other.roles} use model "
            f"'{into.model_name}' at {into.api_endpoint} with different providers or keys."
        )
    into.roles.extend(other.roles)
    for capability in other.capabilities:
        if capability not in into.capabilities:
            into.capabilities.append(capability)
    into.vision_backbone = _merge_backbones(into, other.vision_backbone)
    into.rates = _merge_rates(into, other.rates)


def _merge_backbones(
    spec: RouterSpec, other: Router.VisionBackbone | None
) -> Router.VisionBackbone | None:
    """Keep the specific backbone when one role says OTHER (or nothing) and the other names one."""
    generic = (None, Router.VisionBackbone.OTHER)
    if spec.vision_backbone in generic:
        return other if other is not None else spec.vision_backbone
    if other in generic or other == spec.vision_backbone:
        return spec.vision_backbone
    raise ValueError(
        f"[populate_routers] Router roles {spec.roles} share model '{spec.model_name}' "
        f"but disagree on its vision backbone ({spec.vision_backbone} vs {other})."
    )


def _merge_rates(spec: RouterSpec, other: Rates | None) -> Rates | None:
    """Keep the router rates one role sets when the other sets none."""
    if other is None or other == spec.rates:
        return spec.rates
    if spec.rates is None:
        return other
    raise ValueError(
        f"[populate_routers] Router roles {spec.roles} share model '{spec.model_name}' "
        f"but disagree on its router rates ({spec.rates} vs {other})."
    )


def resolve_router_specs() -> dict[str, RouterSpec]:
    """Return every router role in `routers.json`, resolved and merged, keyed by role."""
    items: list[dict[str, Any]] = load_config(CONFIG_PATH, "populate_routers").get(
        "routers", []
    )
    by_target: dict[tuple[str, str], RouterSpec] = {}
    by_role: dict[str, RouterSpec] = {}
    for item in items:
        spec = _resolve_spec(item)
        role = spec.roles[0]
        if role in by_role:
            raise ValueError(f"[populate_routers] Duplicate router role '{role}'.")
        key = (spec.model_name, spec.api_endpoint)
        if key in by_target:
            _merge(by_target[key], spec)
            spec = by_target[key]
        else:
            by_target[key] = spec
        by_role[role] = spec
    return by_role


def find_router(session: Session, role: str) -> Router:
    """Return the Router row seeded for a role, or raise if it doesn't exist yet."""
    specs = resolve_router_specs()
    spec = specs.get(role.lower())
    if spec is None:
        raise ValueError(
            f"Unknown router role '{role}'. Roles in routers.json: {', '.join(specs)}."
        )
    router = _existing_router(session, spec.model_name, spec.api_endpoint)
    if router is None:
        raise ValueError(
            f"No Router for role '{role}' (model '{spec.model_name}'). Run populate_routers first."
        )
    return router


def _existing_router(
    session: Session, model_name: str, api_endpoint: str
) -> Router | None:
    """
    Return an existing Router matching model_name + api_endpoint, or None.
    """
    return session.exec(
        select(Router).where(
            (Router.model_name == model_name) & (Router.api_endpoint == api_endpoint)
        )
    ).first()


def _create_router(session: Session, spec: RouterSpec) -> Router:
    """
    Create and persist a Router record.
    """
    input_rate, output_rate = spec.rates or (None, None)
    router = Router(
        api_key=spec.api_key,
        model_name=spec.model_name,
        api_endpoint=spec.api_endpoint,
        provider_type=spec.provider_type,
        capabilities=list(spec.capabilities),
        vision_backbone=spec.vision_backbone,
        input_rate=input_rate,
        output_rate=output_rate,
    )
    session.add(router)
    session.commit()
    session.refresh(router)
    print(
        f"[populate_routers] Created {spec.provider_type.value} router for model "
        f"'{spec.model_name}' (roles: {', '.join(spec.roles)})."
    )
    return router


def _extend_router(session: Session, router: Router, spec: RouterSpec) -> bool:
    """Add what a spec gives an existing Router and it lacks: capabilities, and router
    rates when it has none (rates an administrator set are kept). Returns whether it
    changed."""
    added = [*_add_capabilities(router, spec), *_add_rates(router, spec)]
    if not added:
        return False
    session.add(router)
    session.commit()
    print(
        f"[populate_routers] Added {', '.join(added)} to router "
        f"'{router.model_name}' (roles: {', '.join(spec.roles)})."
    )
    return True


def _add_capabilities(router: Router, spec: RouterSpec) -> list[str]:
    """Give the router the capabilities of the spec it lacks; return their names."""
    missing = [c for c in spec.capabilities if not router.supports_capabilities(c)]
    if not missing:
        return []
    router.capabilities = [*router.capabilities, *missing]
    if router.vision_backbone in (None, Router.VisionBackbone.OTHER):
        router.vision_backbone = spec.vision_backbone
    router.normalize_vision_backbone()
    return [c.value for c in missing]


def _add_rates(router: Router, spec: RouterSpec) -> list[str]:
    """Give an unpriced router the router rates of the spec, unless an administrator
    made it an OpenRouter router since; return what was added."""
    if (
        spec.rates is None
        or router.input_rate is not None
        or router.provider_type == Router.Provider.OPENROUTER
    ):
        return []
    router.input_rate, router.output_rate = spec.rates
    return ["router rates"]


def populate_routers(engine: Engine) -> None:
    """
    Populate Router entries based on JSON configuration.
    An existing router for (model_name, api_endpoint) is kept, gaining any capability it lacks.
    """
    specs = resolve_router_specs()
    if not specs:
        print("[populate_routers] No routers found in JSON configuration.")
        return

    created = 0
    kept = 0
    unique_specs = list({id(spec): spec for spec in specs.values()}.values())
    with Session(engine) as session:
        for spec in unique_specs:
            existing = _existing_router(session, spec.model_name, spec.api_endpoint)
            if existing is None:
                _ = _create_router(session, spec)
                created += 1
            else:
                _ = _extend_router(session, existing, spec)
                kept += 1

    print(
        f"[populate_routers] Completed. Created: {created}, Kept (already existed): {kept}"
    )
