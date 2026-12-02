from collections.abc import Callable

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from database.agents.models import Agent
from database.auth.models import User
from database.provider.models import Router, RouterCreate, RouterPublic, RouterUpdate
from tests.unit.shared.auth_helpers import make_auth_headers


def make_router_create(
    capabilities: list[Router.Capability] | None = None,
    vision_backbone: Router.VisionBackbone | None = None,
) -> RouterCreate:
    payload = RouterCreate(
        api_key="super-secret",
        model_name="gpt-4o-mini",
        api_endpoint="https://example.test/v1",
        provider_type=Router.Provider.OPENAI,
    )
    if capabilities is not None:
        payload.capabilities = capabilities
    if vision_backbone is not None:
        payload.vision_backbone = vision_backbone
    return payload


def persist_router(session: Session) -> Router:
    router_obj = Router(**make_router_create().model_dump())
    session.add(router_obj)
    session.commit()
    session.refresh(router_obj)
    return router_obj


##############################
# -- Permissions
##############################


def test_router_create_requires_admin(
    session: Session, mock_user: User, client: TestClient
):
    payload = make_router_create()
    headers = make_auth_headers(mock_user, session)

    response = client.post("/provider/", json=payload.model_dump(), headers=headers)

    assert response.status_code == status.HTTP_403_FORBIDDEN


def test_router_update_requires_admin(
    session: Session, mock_user: User, client: TestClient
):
    router_obj = persist_router(session)
    payload = RouterUpdate(model_name="different")
    headers = make_auth_headers(mock_user, session)

    response = client.patch(
        f"/provider/{router_obj.id}",
        json=payload.model_dump(exclude_unset=True),
        headers=headers,
    )

    assert response.status_code == status.HTTP_403_FORBIDDEN


def test_router_replace_requires_admin(
    session: Session, mock_user: User, client: TestClient
):
    router_obj = persist_router(session)
    payload = make_router_create()
    headers = make_auth_headers(mock_user, session)

    response = client.put(
        f"/provider/{router_obj.id}",
        json=payload.model_dump(exclude_unset=True),
        headers=headers,
    )

    assert response.status_code == status.HTTP_403_FORBIDDEN


def test_router_delete_requires_admin(
    session: Session, mock_user: User, client: TestClient
):
    router_obj = persist_router(session)
    headers = make_auth_headers(mock_user, session)

    response = client.delete(f"/provider/{router_obj.id}", headers=headers)

    assert response.status_code == status.HTTP_403_FORBIDDEN


##############################
# -- Security + Happy path
##############################


def test_router_get_returns_public_fields(session: Session):
    router_obj = persist_router(session)
    public = RouterPublic.model_validate(router_obj)

    assert public.id == router_obj.id
    assert not hasattr(public, "api_key")


def test_router_admin_update_does_not_leak_api_key(
    session: Session, mock_admin: User, client: TestClient
):
    router_obj = persist_router(session)
    headers = make_auth_headers(mock_admin, session)

    response = client.patch(
        f"/provider/{router_obj.id}",
        json=RouterUpdate(model_name="new-model").model_dump(exclude_unset=True),
        headers=headers,
    )
    obj = RouterPublic.model_validate_json(response.content)

    assert obj.model_name == "new-model"
    assert not hasattr(obj, "api_key")


def test_router_admin_create_does_not_leak_api_key(
    session: Session, mock_admin: User, client: TestClient
):
    headers = make_auth_headers(mock_admin, session)
    response = client.post(
        "/provider/", json=make_router_create().model_dump(), headers=headers
    )
    obj = RouterPublic.model_validate_json(response.content)

    assert response.status_code == status.HTTP_201_CREATED
    assert not hasattr(obj, "api_key")


##############################
# -- More happy path
##############################


def test_router_admin_delete_removes_router(
    session: Session, mock_admin: User, client: TestClient
):
    router_obj = persist_router(session)
    router_id = router_obj.id
    headers = make_auth_headers(mock_admin, session)

    response = client.delete(f"/provider/{router_id}", headers=headers)

    assert response.status_code == status.HTTP_204_NO_CONTENT
    assert session.get(Router, router_id) is None


def test_router_delete_of_a_router_in_use_keeps_both(
    session: Session, mock_admin: User, mock_agent: Agent, client: TestClient
):
    headers = make_auth_headers(mock_admin, session)
    router_id = mock_agent.router_id

    response = client.delete(f"/provider/{router_id}", headers=headers)

    assert response.status_code == status.HTTP_409_CONFLICT
    assert (
        response.json()["detail"] == "The Router is still referenced by other records."
    )
    session.expire_all()
    assert session.get(Router, router_id) is not None
    assert session.get_one(Agent, mock_agent.id).router_id == router_id


def test_router_admin_replace_replaces(
    session: Session, mock_admin: User, client: TestClient
):
    router_obj = persist_router(session)
    before = router_obj.updated_at
    headers = make_auth_headers(mock_admin, session)
    new_router = RouterCreate(
        api_key="another-secret",
        model_name="gpt-4o",
        api_endpoint="https://example.test/v2",
        provider_type=Router.Provider.OPENROUTER,
    )

    response = client.put(
        f"/provider/{router_obj.id}",
        json=new_router.model_dump(),
        headers=headers,
    )
    obj = RouterPublic.model_validate_json(response.content)

    assert obj.updated_at >= before
    assert obj.model_name == "gpt-4o"
    assert obj.api_endpoint == "https://example.test/v2"
    assert obj.provider_type == Router.Provider.OPENROUTER


def test_router_admin_patch_patches(
    session: Session, mock_admin: User, client: TestClient
):
    router_obj = persist_router(session)
    before = router_obj.updated_at
    headers = make_auth_headers(mock_admin, session)

    response = client.patch(
        f"/provider/{router_obj.id}",
        json=RouterUpdate(api_endpoint="https://example.test/v2").model_dump(
            exclude_unset=True
        ),
        headers=headers,
    )
    obj = RouterPublic.model_validate_json(response.content)

    assert obj.updated_at >= before
    assert obj.api_endpoint == "https://example.test/v2"
    assert obj.model_name == router_obj.model_name  # Unchanged
    assert obj.provider_type == router_obj.provider_type  # Unchanged


##############################
# -- Capabilities
##############################


def test_router_create_defaults_capabilities_to_text(
    session: Session, mock_admin: User, client: TestClient
):
    headers = make_auth_headers(mock_admin, session)

    response = client.post(
        "/provider/", json=make_router_create().model_dump(mode="json"), headers=headers
    )

    assert response.status_code == status.HTTP_201_CREATED
    assert response.json()["capabilities"] == ["TEXT"]


def test_router_create_accepts_vision_capability(
    session: Session, mock_admin: User, client: TestClient
):
    headers = make_auth_headers(mock_admin, session)
    payload = make_router_create(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION]
    )

    response = client.post(
        "/provider/", json=payload.model_dump(mode="json"), headers=headers
    )

    assert response.status_code == status.HTTP_201_CREATED
    assert response.json()["capabilities"] == ["TEXT", "VISION"]


def test_router_patch_updates_capabilities(
    session: Session,
    mock_admin: User,
    client: TestClient,
    mock_router: Router,
):
    headers = make_auth_headers(mock_admin, session)
    payload = RouterUpdate(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION]
    )

    response = client.patch(
        f"/provider/{mock_router.id}",
        json=payload.model_dump(mode="json", exclude_unset=True),
        headers=headers,
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["capabilities"] == ["TEXT", "VISION"]


def test_router_patch_rejects_removing_capability_required_by_agent(
    session: Session,
    mock_admin: User,
    client: TestClient,
    make_agent: Callable[..., Agent],
    mock_vision_router: Router,
):
    _ = make_agent(
        router=mock_vision_router,
        input_type=Agent.InputType.IMAGETEXT,
    )
    headers = make_auth_headers(mock_admin, session)
    payload = RouterUpdate(capabilities=[Router.Capability.TEXT])

    response = client.patch(
        f"/provider/{mock_vision_router.id}",
        json=payload.model_dump(mode="json", exclude_unset=True),
        headers=headers,
    )

    assert response.status_code == status.HTTP_409_CONFLICT
    assert "VISION" in response.json()["detail"]


def test_router_replace_rejects_removing_capability_required_by_agent(
    session: Session,
    mock_admin: User,
    client: TestClient,
    make_agent: Callable[..., Agent],
    mock_vision_router: Router,
):
    _ = make_agent(
        router=mock_vision_router,
        input_type=Agent.InputType.IMAGETEXT,
    )
    headers = make_auth_headers(mock_admin, session)
    payload = make_router_create(capabilities=[Router.Capability.TEXT])

    response = client.put(
        f"/provider/{mock_vision_router.id}",
        json=payload.model_dump(mode="json"),
        headers=headers,
    )

    assert response.status_code == status.HTTP_409_CONFLICT
    assert "VISION" in response.json()["detail"]


##############################
# -- Vision backbone
##############################


def test_router_create_defaults_vision_backbone_to_none_for_text(
    session: Session, mock_admin: User, client: TestClient
):
    headers = make_auth_headers(mock_admin, session)

    response = client.post(
        "/provider/", json=make_router_create().model_dump(mode="json"), headers=headers
    )

    assert response.status_code == status.HTTP_201_CREATED
    assert response.json()["vision_backbone"] is None


def test_router_create_defaults_vision_backbone_to_other_for_vision(
    session: Session, mock_admin: User, client: TestClient
):
    headers = make_auth_headers(mock_admin, session)
    payload = make_router_create(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION]
    )

    response = client.post(
        "/provider/", json=payload.model_dump(mode="json"), headers=headers
    )

    assert response.status_code == status.HTTP_201_CREATED
    assert response.json()["vision_backbone"] == "OTHER"


def test_router_create_accepts_vision_backbone(
    session: Session, mock_admin: User, client: TestClient
):
    headers = make_auth_headers(mock_admin, session)
    payload = make_router_create(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION],
        vision_backbone=Router.VisionBackbone.QWEN3_5,
    )

    response = client.post(
        "/provider/", json=payload.model_dump(mode="json"), headers=headers
    )

    assert response.status_code == status.HTTP_201_CREATED
    assert response.json()["vision_backbone"] == "QWEN3.5"


def test_router_create_ignores_vision_backbone_without_vision(
    session: Session, mock_admin: User, client: TestClient
):
    headers = make_auth_headers(mock_admin, session)
    payload = make_router_create(
        capabilities=[Router.Capability.TEXT],
        vision_backbone=Router.VisionBackbone.QWEN2_5,
    )

    response = client.post(
        "/provider/", json=payload.model_dump(mode="json"), headers=headers
    )

    assert response.status_code == status.HTTP_201_CREATED
    assert response.json()["vision_backbone"] is None


def test_router_create_rejects_unknown_vision_backbone(
    session: Session, mock_admin: User, client: TestClient
):
    headers = make_auth_headers(mock_admin, session)
    payload = {
        "api_key": "super-secret",
        "model_name": "gpt-4o-mini",
        "api_endpoint": "https://example.test/v1",
        "provider_type": "OPENAI",
        "capabilities": ["TEXT", "VISION"],
        "vision_backbone": "UNKNOWN",
    }

    response = client.post("/provider/", json=payload, headers=headers)

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_router_patch_updates_vision_backbone(
    session: Session,
    mock_admin: User,
    client: TestClient,
    mock_vision_router: Router,
):
    headers = make_auth_headers(mock_admin, session)
    payload = RouterUpdate(vision_backbone=Router.VisionBackbone.QWEN2_5)

    response = client.patch(
        f"/provider/{mock_vision_router.id}",
        json=payload.model_dump(mode="json", exclude_unset=True),
        headers=headers,
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["vision_backbone"] == "QWEN2.5"


def test_router_patch_adding_vision_defaults_vision_backbone_to_other(
    session: Session,
    mock_admin: User,
    client: TestClient,
    mock_router: Router,
):
    headers = make_auth_headers(mock_admin, session)
    payload = RouterUpdate(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION]
    )

    response = client.patch(
        f"/provider/{mock_router.id}",
        json=payload.model_dump(mode="json", exclude_unset=True),
        headers=headers,
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["vision_backbone"] == "OTHER"


def test_router_patch_removing_vision_clears_vision_backbone(
    session: Session,
    mock_admin: User,
    client: TestClient,
    mock_vision_router: Router,
):
    headers = make_auth_headers(mock_admin, session)
    payload = RouterUpdate(capabilities=[Router.Capability.TEXT])

    response = client.patch(
        f"/provider/{mock_vision_router.id}",
        json=payload.model_dump(mode="json", exclude_unset=True),
        headers=headers,
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["vision_backbone"] is None


def test_router_replace_updates_vision_backbone(
    session: Session,
    mock_admin: User,
    client: TestClient,
    mock_vision_router: Router,
):
    headers = make_auth_headers(mock_admin, session)
    payload = make_router_create(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION],
        vision_backbone=Router.VisionBackbone.QWEN3_5,
    )

    response = client.put(
        f"/provider/{mock_vision_router.id}",
        json=payload.model_dump(mode="json"),
        headers=headers,
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["vision_backbone"] == "QWEN3.5"


##############################
# -- Router rates
##############################


def _router_json(**changes: object) -> dict[str, object]:
    return {**make_router_create().model_dump(mode="json"), **changes}


def test_router_rates_set_on_create_are_shown_to_every_user(
    session: Session, mock_admin: User, mock_user: User, client: TestClient
):
    created = client.post(
        "/provider/",
        json=_router_json(input_rate=0.5, output_rate=1.5),
        headers=make_auth_headers(mock_admin, session),
    )

    response = client.get(
        f"/provider/{created.json()['id']}",
        headers=make_auth_headers(mock_user, session),
    )

    assert created.status_code == status.HTTP_201_CREATED
    assert response.json()["input_rate"] == 0.5
    assert response.json()["output_rate"] == 1.5


@pytest.mark.parametrize(
    ("method", "rates"),
    [
        ("post", {"input_rate": 0.5}),
        ("post", {"input_rate": -0.5, "output_rate": 1.5}),
        ("put", {"output_rate": 1.5}),
        ("patch", {"input_rate": -0.5, "output_rate": 1.5}),
        (
            "post",
            {"provider_type": "openrouter", "input_rate": 0.5, "output_rate": 1.5},
        ),
    ],
    ids=[
        "create lone",
        "create negative",
        "replace lone",
        "update negative",
        "create on openrouter",
    ],
)
def test_router_writes_reject_lone_or_negative_router_rates(
    session: Session,
    mock_admin: User,
    client: TestClient,
    make_router: Callable[..., Router],
    method: str,
    rates: dict[str, float],
):
    router_obj = make_router()
    url, body = {
        "post": ("/provider/", _router_json(**rates)),
        "put": (f"/provider/{router_obj.id}", _router_json(**rates)),
        "patch": (f"/provider/{router_obj.id}", rates),
    }[method]

    response = client.request(
        method, url, json=body, headers=make_auth_headers(mock_admin, session)
    )
    session.rollback()  # The rejected request shares the test's session.

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert [(r.input_rate, r.output_rate) for r in session.exec(select(Router))] == [
        (None, None)
    ]


def test_router_patch_clears_router_rates_sent_as_null(
    session: Session,
    mock_admin: User,
    client: TestClient,
    make_router: Callable[..., Router],
):
    router_obj = make_router(input_rate=0.5, output_rate=1.5)

    response = client.patch(
        f"/provider/{router_obj.id}",
        json={"input_rate": None, "output_rate": None},
        headers=make_auth_headers(mock_admin, session),
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["input_rate"] is None
    assert response.json()["output_rate"] is None
    assert response.json()["model_name"] == router_obj.model_name  # Unchanged


def test_router_patch_rejects_leaving_a_lone_router_rate(
    session: Session,
    mock_admin: User,
    client: TestClient,
    make_router: Callable[..., Router],
):
    router_obj = make_router(input_rate=0.5, output_rate=1.5)

    response = client.patch(
        f"/provider/{router_obj.id}",
        json={"input_rate": None},
        headers=make_auth_headers(mock_admin, session),
    )
    session.rollback()  # The rejected request shares the test's session.

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert (router_obj.input_rate, router_obj.output_rate) == (0.5, 1.5)


def test_router_patch_rejects_switching_a_priced_router_to_openrouter(
    session: Session,
    mock_admin: User,
    client: TestClient,
    make_router: Callable[..., Router],
):
    router_obj = make_router(input_rate=0.5, output_rate=1.5)

    response = client.patch(
        f"/provider/{router_obj.id}",
        json={"provider_type": "openrouter"},
        headers=make_auth_headers(mock_admin, session),
    )
    session.rollback()  # The rejected request shares the test's session.

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert router_obj.provider_type == Router.Provider.OPENAI


def test_router_patch_keeps_the_router_rate_it_does_not_send(
    session: Session,
    mock_admin: User,
    client: TestClient,
    make_router: Callable[..., Router],
):
    router_obj = make_router(input_rate=0.5, output_rate=1.5)

    response = client.patch(
        f"/provider/{router_obj.id}",
        json={"input_rate": 0.4, "provider_type": "vllm"},
        headers=make_auth_headers(mock_admin, session),
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["provider_type"] == "vllm"
    assert response.json()["input_rate"] == 0.4
    assert response.json()["output_rate"] == 1.5


@pytest.mark.parametrize(
    ("rates", "expected"),
    [({}, (None, None)), ({"input_rate": 0.2, "output_rate": 0.8}, (0.2, 0.8))],
    ids=["without rates clears them", "with rates sets them"],
)
def test_router_replace_sets_exactly_the_router_rates_it_sends(
    session: Session,
    mock_admin: User,
    client: TestClient,
    make_router: Callable[..., Router],
    rates: dict[str, float],
    expected: tuple[float | None, float | None],
):
    router_obj = make_router(input_rate=0.5, output_rate=1.5)

    response = client.put(
        f"/provider/{router_obj.id}",
        json=_router_json(**rates),
        headers=make_auth_headers(mock_admin, session),
    )

    assert response.status_code == status.HTTP_200_OK
    assert (response.json()["input_rate"], response.json()["output_rate"]) == (expected)
