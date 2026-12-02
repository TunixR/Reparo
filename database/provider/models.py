import enum
import uuid
from datetime import UTC, datetime
from typing import Any, override

from sqlalchemy import CheckConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Column, Enum, Field, Relationship, SQLModel
from strands.models import Model

from database.provider.pricing import (
    OPENROUTER_PRICING,
    TOKENS_PER_RATE,
    UNKNOWN_COST,
    UNKNOWN_RATES,
    Rates,
)
from database.provider.scripts.image import Qwen2_5ImageResizer
from observability.instrumentation.genai import TracedOpenAIModel

ROUTER_RATES_CHECK = (
    "(input_rate IS NULL AND output_rate IS NULL)"
    " OR (provider_type <> 'OPENROUTER'"
    " AND input_rate IS NOT NULL AND output_rate IS NOT NULL"
    " AND input_rate >= 0 AND output_rate >= 0)"
)
"""Router rates are set together or not at all, never negative, and never on an
OpenRouter router, which is priced from OpenRouter's catalogue. The ``IS NOT NULL``
tests matter: a comparison with NULL is unknown, which a CHECK lets through."""
_RATE_FIELDS = {"input_rate", "output_rate"}


class Router(SQLModel, table=True):
    __table_args__ = (CheckConstraint(ROUTER_RATES_CHECK, name="router_rates_valid"),)

    class Provider(str, enum.Enum):
        OPENAI = "openai"
        OPENROUTER = "openrouter"
        VLLM = "vllm"

    class Capability(str, enum.Enum):
        TEXT = "TEXT"
        VISION = "VISION"

    class VisionBackbone(str, enum.Enum):
        OTHER = "OTHER"
        QWEN2_5 = "QWEN2.5"
        QWEN3_5 = "QWEN3.5"

    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        description="Unique identifier for the router.",
        primary_key=True,
    )
    # Encrypted API key for accessing the router service
    api_key: str = Field(..., description="API key for accessing the router service.")
    model_name: str = Field(..., description="Name of the model used by the router.")
    api_endpoint: str = Field(..., description="API endpoint of the provider.")
    provider_type: Provider = Field(
        Provider.OPENAI,
        sa_column=Column(
            Enum(Provider),
            nullable=False,
            default=Provider.OPENAI,
        ),
        description="The type of input the agent can process.",
    )
    capabilities: list[Capability] = Field(
        default_factory=lambda: [Router.Capability.TEXT],
        sa_type=JSONB,
        description="Capabilities supported by the model behind this router.",
    )
    vision_backbone: VisionBackbone | None = Field(
        default=None,
        sa_column=Column(Enum(VisionBackbone), nullable=True),
        description=(
            "Vision backbone used by the model. Defaults to OTHER for "
            "vision-capable routers and stays unset otherwise."
        ),
    )

    input_rate: float | None = Field(
        default=None,
        description=(
            "Price of input tokens, in dollars per million tokens, set together with "
            "output_rate. Never set on OpenRouter routers, priced from its catalogue."
        ),
    )
    output_rate: float | None = Field(
        default=None,
        description=(
            "Price of output tokens, in dollars per million tokens, set together with "
            "input_rate. Never set on OpenRouter routers, priced from its catalogue."
        ),
    )

    agents: list["Agent"] = (  # noqa: F821 # pyright: ignore[reportUndefinedVariable]
        Relationship(
            back_populates="router",
        )
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Timestamp of when the router was created.",
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Timestamp of when the router was last updated.",
    )

    # Overrides get to not retun the api_key
    @override
    def model_dump(self, *args: Any, **kwargs: Any):
        data = super().model_dump(*args, **kwargs)
        data.pop("api_key", None)
        return data

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)
        self.normalize_vision_backbone()

    def supports_capabilities(self, *capabilities: Capability) -> bool:
        """Return whether the router supports every requested capability."""
        available = {self.Capability(capability) for capability in self.capabilities}
        return all(capability in available for capability in capabilities)

    def normalize_vision_backbone(self) -> None:
        """Keep the vision backbone consistent with the router capabilities."""
        available = {self.Capability(capability) for capability in self.capabilities}
        if self.Capability.VISION not in available:
            self.vision_backbone = None
        elif self.vision_backbone is None:
            self.vision_backbone = self.VisionBackbone.OTHER

    def relative_dim(self, height: int, width: int) -> list[int]:
        """Return the image dimensions the model actually interprets.

        This mirrors the coordinate space the vision backbone reports actions
        in: Qwen2.5 uses its smart-resized dimensions, Qwen3.5 uses a fixed
        1000x1000 space, and every other backbone keeps the original size.
        """
        if height <= 0 or width <= 0:
            raise ValueError("Image dimensions must be positive.")

        if self.vision_backbone == self.VisionBackbone.QWEN3_5:
            return [1000, 1000]
        if self.vision_backbone == self.VisionBackbone.QWEN2_5:
            resized_height, resized_width = Qwen2_5ImageResizer.smart_resize(
                height, width
            )
            return [resized_height, resized_width]
        return [height, width]

    def original_coords(
        self, x: float, y: float, width: int, height: int
    ) -> list[float]:
        """Map model-space coordinates back to original-image coordinates."""
        model_height, model_width = self.relative_dim(height, width)
        if x > 1 or y > 1:  # Coords in range [0.0, model_width/height]
            return [
                x * width / model_width,
                y * height / model_height,
            ]
        # Otherwise the coords are fractions of the image size.
        return [
            x * width,
            y * height,
        ]

    def get_model(self, **params: Any) -> Model:
        """Return the model instance for the router.

        Args:
            **params: Request parameters sent with every model call (e.g.
                ``reasoning_effort``), as chosen by the agent using the model.
        """
        if self.provider_type in {
            self.Provider.OPENAI,
            self.Provider.VLLM,
            self.Provider.OPENROUTER,
        }:
            return TracedOpenAIModel(
                client_args={
                    "api_key": self.api_key or "api-key",
                    "base_url": self.api_endpoint,
                },
                stream=True,
                model_id=self.model_name,
                params=params,
            )

        raise NotImplementedError(
            f"Router provider {self.provider_type} not yet implemented."
        )

    async def get_rates(self) -> Rates:
        """Return the input and output prices of the router model, in dollars per
        million tokens: OpenRouter's catalogue for an OpenRouter router, otherwise the
        router's own rates, or `UNKNOWN_RATES` when it has none."""
        if self.provider_type == self.Provider.OPENROUTER:
            return await OPENROUTER_PRICING.rates(self.model_name)
        if self.input_rate is not None and self.output_rate is not None:
            return self.input_rate, self.output_rate
        return UNKNOWN_RATES

    async def get_conversation_cost(
        self, input_tokens: int, output_tokens: int
    ) -> float:
        """Return the cost of a conversation of ``input_tokens`` and ``output_tokens``,
        in dollars, or `UNKNOWN_COST` when the router model has no known price."""
        input_rate, output_rate = await self.get_rates()
        if input_rate < 0 or output_rate < 0:
            return UNKNOWN_COST

        return (
            input_tokens * input_rate + output_tokens * output_rate
        ) / TOKENS_PER_RATE


def check_router_rates(
    provider_type: Router.Provider, input_rate: float | None, output_rate: float | None
) -> None:
    """Raise `ValueError` unless a router of ``provider_type`` may carry these router
    rates: the rule `ROUTER_RATES_CHECK` holds in the database."""
    if (input_rate is None) != (output_rate is None):
        raise ValueError("Set input_rate and output_rate together, or neither.")
    if input_rate is None:
        return
    if provider_type == Router.Provider.OPENROUTER:
        raise ValueError(
            "OpenRouter routers are priced from OpenRouter's catalogue and can't carry "
            "router rates: clear input_rate and output_rate."
        )
    if any(rate is not None and rate < 0 for rate in (input_rate, output_rate)):
        raise ValueError("Router rates can't be negative.")


class RouterPublic(SQLModel):
    id: uuid.UUID
    model_name: str
    api_endpoint: str
    provider_type: Router.Provider
    capabilities: list[Router.Capability]
    vision_backbone: Router.VisionBackbone | None
    input_rate: float | None
    output_rate: float | None
    created_at: datetime
    updated_at: datetime


class RouterCreate(SQLModel):
    """Schema for creating a new router."""

    api_key: str = Field(description="API key for accessing the router service.")
    model_name: str = Field(description="Name of the model used by the router.")
    api_endpoint: str = Field(description="API endpoint of the provider.")
    provider_type: Router.Provider = Field(
        default=Router.Provider.OPENROUTER,
        description="The provider type backing this router.",
    )
    capabilities: list[Router.Capability] = Field(
        default_factory=lambda: [Router.Capability.TEXT],
        description="Capabilities supported by the model behind this router.",
    )
    vision_backbone: Router.VisionBackbone | None = Field(
        default=None,
        description=(
            "Vision backbone used by the model. Defaults to OTHER for "
            "vision-capable routers and stays unset otherwise."
        ),
    )
    input_rate: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Price of input tokens, in dollars per million tokens. Set it with "
            "output_rate, or neither: runs are then of unknown cost. OpenRouter routers "
            "take none; they are priced from OpenRouter's catalogue."
        ),
    )
    output_rate: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Price of output tokens, in dollars per million tokens. Set it with "
            "input_rate, or neither: runs are then of unknown cost. OpenRouter routers "
            "take none; they are priced from OpenRouter's catalogue."
        ),
    )


class RouterUpdate(SQLModel):
    """Schema for updating an existing router."""

    api_key: str | None = Field(
        default=None, description="API key for accessing the router service."
    )
    model_name: str | None = Field(
        default=None, description="Name of the model used by the router."
    )
    api_endpoint: str | None = Field(
        default=None, description="API endpoint of the provider."
    )
    provider_type: Router.Provider | None = Field(
        default=None, description="The provider type backing this router."
    )
    capabilities: list[Router.Capability] | None = Field(
        default=None,
        description="Capabilities supported by the model behind this router.",
    )
    vision_backbone: Router.VisionBackbone | None = Field(
        default=None,
        description="Vision backbone used by the model behind this router.",
    )
    input_rate: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Price of input tokens, in dollars per million tokens. Unlike the other "
            "fields, null clears it (send output_rate null too)."
        ),
    )
    output_rate: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Price of output tokens, in dollars per million tokens. Unlike the other "
            "fields, null clears it (send input_rate null too)."
        ),
    )

    def changes(self) -> dict[str, object]:
        """The fields to set on the router: every field sent with a value, and the
        router rates sent even as null, since a null rate clears it."""
        return {
            **self.model_dump(exclude_none=True),
            **self.model_dump(include=_RATE_FIELDS, exclude_unset=True),
        }
