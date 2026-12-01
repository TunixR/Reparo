from collections.abc import Callable

import httpx
import pytest
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session

from database.provider import models
from database.provider.models import Router
from database.provider.pricing import OPENROUTER_MODELS_URL, PricingCatalogue


def test_router_defaults_to_text_capability(make_router: Callable[..., Router]):
    router = make_router()

    assert router.capabilities == [Router.Capability.TEXT]


def test_router_defaults_vision_backbone_to_none_without_vision(
    make_router: Callable[..., Router],
):
    router = make_router()

    assert router.vision_backbone is None


def test_router_defaults_vision_backbone_to_other_with_vision(
    make_router: Callable[..., Router],
):
    router = make_router(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION]
    )

    assert router.vision_backbone == Router.VisionBackbone.OTHER


def test_router_clears_vision_backbone_without_vision(
    make_router: Callable[..., Router],
):
    router = make_router(
        capabilities=[Router.Capability.TEXT],
        vision_backbone=Router.VisionBackbone.QWEN3_5,
    )

    assert router.vision_backbone is None


def test_router_supports_configured_capabilities(
    make_router: Callable[..., Router],
):
    text_router = make_router()
    vision_router = make_router(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION]
    )

    assert text_router.supports_capabilities(Router.Capability.TEXT)
    assert not text_router.supports_capabilities(Router.Capability.VISION)
    assert vision_router.supports_capabilities(Router.Capability.TEXT)
    assert vision_router.supports_capabilities(Router.Capability.VISION)


def test_router_capabilities_persist_as_json(
    session: Session, make_router: Callable[..., Router]
):
    router = make_router(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION]
    )

    persisted = session.get(Router, router.id)

    assert persisted is not None
    assert [Router.Capability(capability) for capability in persisted.capabilities] == [
        Router.Capability.TEXT,
        Router.Capability.VISION,
    ]


def test_router_vision_backbone_persists(
    session: Session, make_router: Callable[..., Router]
):
    router = make_router(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION],
        vision_backbone=Router.VisionBackbone.QWEN2_5,
    )
    session.expire_all()

    persisted = session.get(Router, router.id)

    assert persisted is not None
    assert persisted.vision_backbone == Router.VisionBackbone.QWEN2_5


##############################
# -- Vision coordinate space
##############################


def test_router_relative_dim_is_identity_for_other_backbone(
    make_router: Callable[..., Router],
):
    router = make_router(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION]
    )

    assert router.relative_dim(1080, 1920) == [1080, 1920]
    assert router.original_coords(540, 960, 1920, 1080) == [540, 960]


def test_router_relative_dim_uses_1000_square_for_qwen35(
    make_router: Callable[..., Router],
):
    router = make_router(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION],
        vision_backbone=Router.VisionBackbone.QWEN3_5,
    )

    assert router.relative_dim(500, 1000) == [1000, 1000]
    assert router.original_coords(500, 250, 500, 1000) == [250, 250]


def test_router_relative_dim_smart_resizes_for_qwen25(
    make_router: Callable[..., Router],
):
    router = make_router(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION],
        vision_backbone=Router.VisionBackbone.QWEN2_5,
    )

    assert router.relative_dim(1000, 1000) == [1008, 1008]
    assert router.original_coords(504, 504, 1000, 1000) == [500, 500]


def test_router_relative_dim_rejects_non_positive_dimensions(
    make_router: Callable[..., Router],
):
    router = make_router()

    with pytest.raises(ValueError, match="positive"):
        router.relative_dim(0, 100)


def test_router_get_model_sends_no_params_by_default(
    make_router: Callable[..., Router],
):
    router = make_router()

    assert router.get_model().get_config().get("params", {}) == {}


def test_router_get_model_forwards_params(make_router: Callable[..., Router]):
    router = make_router()

    model = router.get_model(reasoning_effort="low", temperature=0.2)

    assert model.get_config()["params"] == {
        "reasoning_effort": "low",
        "temperature": 0.2,
    }


@pytest.mark.asyncio
async def test_router_cost_is_in_dollars_priced_by_the_openrouter_catalogue(
    make_router: Callable[..., Router], monkeypatch: pytest.MonkeyPatch
):
    fetched: list[httpx.URL] = []

    def catalogue(request: httpx.Request) -> httpx.Response:
        fetched.append(request.url)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "vendor/model",
                        # $3 and $15 per million tokens, as OpenRouter publishes them.
                        "pricing": {"prompt": "0.000003", "completion": "0.000015"},
                    }
                ]
            },
        )

    monkeypatch.setattr(
        models,
        "OPENROUTER_PRICING",
        PricingCatalogue(
            OPENROUTER_MODELS_URL, transport=httpx.MockTransport(catalogue)
        ),
    )
    openrouter = make_router(
        provider_type=Router.Provider.OPENROUTER, model_name="vendor/model"
    )
    unlisted = make_router(
        provider_type=Router.Provider.OPENROUTER, model_name="vendor/unlisted"
    )
    vllm = make_router(provider_type=Router.Provider.VLLM, model_name="vendor/model")

    # 10,000 tokens at $3/M plus 2,000 tokens at $15/M: $0.03 + $0.03.
    assert await openrouter.get_conversation_cost(10_000, 2_000) == pytest.approx(0.06)
    assert await unlisted.get_conversation_cost(10_000, 2_000) == -1.0
    assert await vllm.get_conversation_cost(10_000, 2_000) == -1.0
    assert fetched == [httpx.URL(OPENROUTER_MODELS_URL)]


@pytest.mark.asyncio
async def test_zero_router_rates_price_a_run_at_nothing_rather_than_unknown(
    make_router: Callable[..., Router],
):
    free = make_router(
        provider_type=Router.Provider.VLLM, input_rate=0.0, output_rate=0.0
    )

    assert await free.get_conversation_cost(10_000, 2_000) == 0.0


@pytest.mark.parametrize(
    ("provider_type", "input_rate", "output_rate"),
    [
        (Router.Provider.OPENAI, 1.0, None),
        (Router.Provider.OPENAI, None, 1.0),
        (Router.Provider.OPENAI, -1.0, 1.0),
        (Router.Provider.OPENAI, 1.0, -1.0),
        (Router.Provider.OPENROUTER, 1.0, 1.0),
    ],
    ids=[
        "input only",
        "output only",
        "negative input",
        "negative output",
        "openrouter",
    ],
)
def test_the_database_rejects_router_rates_that_are_lone_negative_or_on_openrouter(
    make_router: Callable[..., Router],
    session: Session,
    provider_type: Router.Provider,
    input_rate: float | None,
    output_rate: float | None,
):
    with pytest.raises(IntegrityError):
        _ = make_router(
            provider_type=provider_type, input_rate=input_rate, output_rate=output_rate
        )
    session.rollback()
