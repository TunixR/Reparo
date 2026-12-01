import os

import dotenv

# Load environment variables from .env file
_ = dotenv.load_dotenv()

POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB = os.getenv("POSTGRES_DB", "reparo")
POSTGRES_USER = os.getenv("POSTGRES_USER", "user")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "password")

POSTGRES_URL = f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
# The app engine's connection pool (database/engine.py). The defaults are SQLAlchemy's;
# POSTGRES_POOL_RECYCLE is in seconds, -1 never recycles a connection for its age.
POSTGRES_POOL_SIZE = int(os.getenv("POSTGRES_POOL_SIZE") or "5")
POSTGRES_MAX_OVERFLOW = int(os.getenv("POSTGRES_MAX_OVERFLOW") or "10")
POSTGRES_POOL_TIMEOUT = float(os.getenv("POSTGRES_POOL_TIMEOUT") or "30")
POSTGRES_POOL_RECYCLE = int(os.getenv("POSTGRES_POOL_RECYCLE") or "-1")

# The app's shared S3 client (s3/utils.py). Keep the downloads all its calls run at once
# below the pool, so that the screenshot uploads of running recoveries always find a
# connection while exports download.
S3_POOL_CONNECTIONS = int(os.getenv("S3_POOL_CONNECTIONS") or "32")
S3_MAX_CONCURRENT_DOWNLOADS = int(os.getenv("S3_MAX_CONCURRENT_DOWNLOADS") or "8")

# LLM provider routers, seeded by populate.py from database/populators/routers.json.
# PROVIDER (openrouter, openai or vllm), PROVIDER_API_BASE and PROVIDER_API_KEY are the defaults
# for every router role; ROUTER_<ROLE>_PROVIDER / _API_BASE / _API_KEY (below) override them.
PROVIDER = os.getenv("PROVIDER") or "openrouter"
PROVIDER_API_KEY = os.getenv("PROVIDER_API_KEY", "")
FREE_PROVIDER_API_KEY = os.getenv("FREE_PROVIDER_API_KEY", "")
PROVIDER_API_BASE = os.getenv("PROVIDER_API_BASE", "")
PROVIDER_MODEL = os.getenv("PROVIDER_MODEL", "")
PROVIDER_VISION_MODEL = os.getenv("PROVIDER_VISION_MODEL", "")
PROVIDER_VISION_TOOL_MODEL = os.getenv("PROVIDER_VISION_TOOL_MODEL", "")
PROVIDER_GROUNDING_MODEL = os.getenv("PROVIDER_GROUNDING_MODEL", "")
PROVIDER_GROUNDING_MODEL_BACKBONE = os.getenv("PROVIDER_GROUNDING_MODEL_BACKBONE", "")
MAX_GUI_IMAGES = int(os.getenv("MAX_GUI_IMAGES", "5"))


def _router_setting(role: str, setting: str, default: str) -> str:
    """ROUTER_<ROLE>_<SETTING> from the environment, or the provider-wide default."""
    return os.getenv(f"ROUTER_{role}_{setting}") or default


# One provider, endpoint and key per router role in database/populators/routers.json.
ROUTER_TEXT_PROVIDER = _router_setting("TEXT", "PROVIDER", PROVIDER)
ROUTER_TEXT_API_BASE = _router_setting("TEXT", "API_BASE", PROVIDER_API_BASE)
ROUTER_TEXT_API_KEY = _router_setting("TEXT", "API_KEY", PROVIDER_API_KEY)
ROUTER_GROUNDING_PROVIDER = _router_setting("GROUNDING", "PROVIDER", PROVIDER)
ROUTER_GROUNDING_API_BASE = _router_setting("GROUNDING", "API_BASE", PROVIDER_API_BASE)
ROUTER_GROUNDING_API_KEY = _router_setting("GROUNDING", "API_KEY", PROVIDER_API_KEY)
ROUTER_UITARS_PROVIDER = _router_setting("UITARS", "PROVIDER", PROVIDER)
ROUTER_UITARS_API_BASE = _router_setting("UITARS", "API_BASE", PROVIDER_API_BASE)
ROUTER_UITARS_API_KEY = _router_setting("UITARS", "API_KEY", PROVIDER_API_KEY)
ROUTER_VISION_PROVIDER = _router_setting("VISION", "PROVIDER", PROVIDER)
ROUTER_VISION_API_BASE = _router_setting("VISION", "API_BASE", PROVIDER_API_BASE)
ROUTER_VISION_API_KEY = _router_setting(
    "VISION", "API_KEY", FREE_PROVIDER_API_KEY or PROVIDER_API_KEY
)
ROUTER_VISION_TOOL_PROVIDER = _router_setting("VISION_TOOL", "PROVIDER", PROVIDER)
ROUTER_VISION_TOOL_API_BASE = _router_setting(
    "VISION_TOOL", "API_BASE", PROVIDER_API_BASE
)
ROUTER_VISION_TOOL_API_KEY = _router_setting(
    "VISION_TOOL", "API_KEY", FREE_PROVIDER_API_KEY or PROVIDER_API_KEY
)


S3_URL = os.getenv("S3_URL", "http://localhost:8333")
S3_BUCKET = os.getenv("S3_BUCKET", "reparo")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "your_access_key")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "your_secret_key")

SECRET_KEY = os.getenv("SECRET_KEY", "your_secret_key")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))
ALGORITHM = os.getenv("ALGORITHM", "HS256")

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")

# Observability (traces and logs exported over OTLP to SigNoz)
OBSERVABILITY_ENABLED = (
    os.getenv("OBSERVABILITY_ENABLED", "true").lower() == "true"
    and os.getenv("OTEL_SDK_DISABLED", "false").lower() != "true"
)
OTEL_SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "reparo-api")
OTEL_SERVICE_NAMESPACE = os.getenv("OTEL_SERVICE_NAMESPACE", "reparo")
DEPLOYMENT_ENVIRONMENT = os.getenv("DEPLOYMENT_ENVIRONMENT", "development")
OTEL_EXPORTER_OTLP_ENDPOINT = os.getenv(
    "OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318"
)
OTEL_TRACES_SAMPLER_ARG = float(os.getenv("OTEL_TRACES_SAMPLER_ARG", "1.0"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_FORMAT = os.getenv("LOG_FORMAT", "json").lower()
LOG_FILE = os.getenv("LOG_FILE") or None
LOG_FILE_MAX_BYTES = int(os.getenv("LOG_FILE_MAX_BYTES", "10000000"))
LOG_FILE_BACKUP_COUNT = int(os.getenv("LOG_FILE_BACKUP_COUNT", "5"))
STRANDS_LOG_LEVEL = os.getenv("STRANDS_LOG_LEVEL", "INFO").upper()
# GenAI semantic-convention opt-in passed to Strands. The tokens SigNoz needs
# (latest conventions, messages as span attributes) are always added.
OTEL_SEMCONV_STABILITY_OPT_IN = os.getenv(
    "OTEL_SEMCONV_STABILITY_OPT_IN",
    "gen_ai_latest_experimental,gen_ai_span_attributes_only",
)
# Longest free text (task names, process models...) put on spans and events.
TELEMETRY_MAX_TEXT_LENGTH = int(os.getenv("TELEMETRY_MAX_TEXT_LENGTH", "120"))

# SigNoz access for tests/integration/observability (not used by the app)
SIGNOZ_CLICKHOUSE_URL = os.getenv("SIGNOZ_CLICKHOUSE_URL") or None
SIGNOZ_CLICKHOUSE_CONTAINER = os.getenv(
    "SIGNOZ_CLICKHOUSE_CONTAINER", "reparo-signoz-clickhouse-1"
)
SIGNOZ_POLL_TIMEOUT = float(os.getenv("SIGNOZ_POLL_TIMEOUT", "60"))
