import uuid
from collections.abc import Callable
from typing import Any

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from httpx import Headers
from sqlmodel import Session

from database.agents.models import (
    Agent,
    AgentCreate,
    AgentTool,
    AgentType,
    AgentUpdate,
    SubAgent,
)
from database.auth.models import User
from database.logging.models import AgentTrace
from database.provider.models import Router
from database.tools.models import Tool
from tests.unit.fixtures.agent_fixtures import LinkSubAgent
from tests.unit.shared.auth_helpers import make_auth_headers
from tests.unit.shared.gui_fakes import UITARS_PARSER


def make_agent_payload(
    router_id: uuid.UUID,
    input_type: Agent.InputType = Agent.InputType.TEXT,
) -> AgentCreate:
    return AgentCreate(
        name="My Agent",
        description="Test agent description",
        prompt="You are a helpful assistant.",
        input_type=input_type,
        enabled=True,
        router_id=router_id,
        type=AgentType.Agent,
    )


def test_agents_list_requires_auth(client: TestClient):
    response = client.get("/agents/")
    assert response.status_code == status.HTTP_401_UNAUTHORIZED


def test_agents_get_requires_auth(mock_agent: Agent, client: TestClient):
    response = client.get(f"/agents/{mock_agent.id}")
    assert response.status_code == status.HTTP_401_UNAUTHORIZED


def test_agents_list_allows_any_user(
    session: Session, mock_user: User, mock_agent: Agent, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.get("/agents/", headers=headers)
    assert response.status_code == status.HTTP_200_OK

    payload = response.json()
    assert any(a["id"] == str(mock_agent.id) for a in payload)


def test_agents_get_allows_any_user(
    session: Session, mock_user: User, mock_agent: Agent, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.get(f"/agents/{mock_agent.id}", headers=headers)
    assert response.status_code == status.HTTP_200_OK
    assert response.json()["id"] == str(mock_agent.id)


def test_agents_get_not_found(session: Session, mock_user: User, client: TestClient):
    headers = make_auth_headers(mock_user, session)
    missing_id = uuid.uuid4()
    response = client.get(f"/agents/{missing_id}", headers=headers)
    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_agents_create_requires_admin(
    session: Session, mock_user: User, mock_router: Router, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.post(
        "/agents/",
        json=make_agent_payload(mock_router.id).model_dump(mode="json"),
        headers=headers,
    )
    assert response.status_code == status.HTTP_403_FORBIDDEN


def test_agents_update_requires_admin(
    session: Session, mock_user: User, mock_agent: Agent, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.patch(
        f"/agents/{mock_agent.id}",
        json=AgentUpdate(description="new description").model_dump(exclude_unset=True),
        headers=headers,
    )
    assert response.status_code == status.HTTP_403_FORBIDDEN


def test_agents_delete_requires_admin(
    session: Session, mock_user: User, mock_agent: Agent, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.delete(f"/agents/{mock_agent.id}", headers=headers)
    assert response.status_code == status.HTTP_403_FORBIDDEN


def test_agents_admin_create_update_delete(
    session: Session,
    mock_admin: User,
    mock_router: Router,
    client: TestClient,
):
    headers = make_auth_headers(mock_admin, session)

    # Create
    create_response = client.post(
        "/agents/",
        json=make_agent_payload(mock_router.id).model_dump(mode="json"),
        headers=headers,
    )
    assert create_response.status_code == status.HTTP_201_CREATED
    created = create_response.json()
    agent_id = created["id"]

    # Update
    update_response = client.patch(
        f"/agents/{agent_id}",
        json=AgentUpdate(description="updated").model_dump(exclude_unset=True),
        headers=headers,
    )
    assert update_response.status_code == status.HTTP_200_OK
    assert update_response.json()["description"] == "updated"

    # Delete
    delete_response = client.delete(f"/agents/{agent_id}", headers=headers)
    assert delete_response.status_code == status.HTTP_204_NO_CONTENT
    assert session.get(Agent, uuid.UUID(agent_id)) is None


def test_agents_delete_of_an_agent_with_traces_keeps_both(
    session: Session,
    mock_admin: User,
    mock_agent: Agent,
    make_agent_trace: Callable[..., AgentTrace],
    client: TestClient,
):
    headers = make_auth_headers(mock_admin, session)
    trace_id = make_agent_trace(agent=mock_agent).id

    response = client.delete(f"/agents/{mock_agent.id}", headers=headers)

    assert response.status_code == status.HTTP_409_CONFLICT
    assert (
        response.json()["detail"] == "The Agent is still referenced by other records."
    )
    session.expire_all()
    assert session.get(Agent, mock_agent.id) is not None
    assert session.get_one(AgentTrace, trace_id).agent_id == mock_agent.id


@pytest.mark.usefixtures("foreign_keys")
def test_agents_delete_of_an_agent_with_tools_deletes_its_tool_links(
    session: Session,
    mock_admin: User,
    mock_agent: Agent,
    mock_tool: Tool,
    client: TestClient,
):
    headers = make_auth_headers(mock_admin, session)
    agent_id, tool_id = mock_agent.id, mock_tool.id
    link = AgentTool(agent_id=agent_id, tool_id=tool_id, limit=None, required=False)
    session.add(link)
    session.commit()
    link_id = link.id

    response = client.delete(f"/agents/{agent_id}", headers=headers)

    assert response.status_code == status.HTTP_204_NO_CONTENT
    session.expire_all()
    assert session.get(Agent, agent_id) is None
    assert session.get(AgentTool, link_id) is None
    assert session.get(Tool, tool_id) is not None


@pytest.mark.usefixtures("foreign_keys")
def test_agents_delete_of_an_agent_with_sub_agents_deletes_its_links(
    session: Session,
    mock_admin: User,
    make_agent: Callable[..., Agent],
    mock_router: Router,
    link_sub_agent: LinkSubAgent,
    client: TestClient,
):
    headers = make_auth_headers(mock_admin, session)
    agent_id = make_agent(router=mock_router, name="Gateway").id
    child_id = make_agent(router=mock_router, name="Handler").id
    link_id = link_sub_agent(agent_id, child_id)

    response = client.delete(f"/agents/{agent_id}", headers=headers)

    assert response.status_code == status.HTTP_204_NO_CONTENT
    session.expire_all()
    assert session.get(Agent, agent_id) is None
    assert session.get(SubAgent, link_id) is None
    assert session.get(Agent, child_id) is not None


@pytest.mark.usefixtures("foreign_keys")
def test_agents_delete_of_an_enabled_sub_agent_is_refused_naming_its_callers(
    session: Session,
    mock_admin: User,
    make_agent: Callable[..., Agent],
    mock_router: Router,
    link_sub_agent: LinkSubAgent,
    client: TestClient,
):
    headers = make_auth_headers(mock_admin, session)
    agent_id = make_agent(router=mock_router, name="Handler").id
    zeta_id = make_agent(router=mock_router, name="Zeta").id
    alpha_id = make_agent(router=mock_router, name="Alpha").id
    link_ids = [
        link_sub_agent(zeta_id, agent_id),
        link_sub_agent(zeta_id, agent_id),
        link_sub_agent(alpha_id, agent_id),
    ]

    response = client.delete(f"/agents/{agent_id}", headers=headers)

    assert response.status_code == status.HTTP_409_CONFLICT
    assert response.json()["detail"]["violations"] == [
        "The agent 'Alpha' calls it as a sub-agent.",
        "The agent 'Zeta' calls it as a sub-agent.",
    ]
    session.expire_all()
    assert session.get(Agent, agent_id) is not None
    assert all(session.get(SubAgent, link_id) for link_id in link_ids)


@pytest.mark.usefixtures("foreign_keys")
def test_agents_delete_of_a_disabled_sub_agent_drops_its_links(
    session: Session,
    mock_admin: User,
    make_agent: Callable[..., Agent],
    mock_router: Router,
    link_sub_agent: LinkSubAgent,
    client: TestClient,
):
    headers = make_auth_headers(mock_admin, session)
    parent_id = make_agent(router=mock_router, name="Gateway").id
    agent_id = make_agent(router=mock_router, name="Retired", enabled=False).id
    link_id = link_sub_agent(parent_id, agent_id)

    response = client.delete(f"/agents/{agent_id}", headers=headers)

    assert response.status_code == status.HTTP_204_NO_CONTENT
    session.expire_all()
    assert session.get(Agent, agent_id) is None
    assert session.get(SubAgent, link_id) is None
    assert session.get(Agent, parent_id) is not None


@pytest.mark.usefixtures("foreign_keys")
def test_agents_remove_sub_agent_deletes_its_links_only(
    session: Session,
    mock_admin: User,
    make_agent: Callable[..., Agent],
    mock_router: Router,
    link_sub_agent: LinkSubAgent,
    client: TestClient,
):
    headers = make_auth_headers(mock_admin, session)
    parent_id = make_agent(router=mock_router, name="Gateway").id
    child_id = make_agent(router=mock_router, name="Handler").id
    other_id = make_agent(router=mock_router, name="Other").id
    removed = [link_sub_agent(parent_id, child_id), link_sub_agent(parent_id, child_id)]
    kept = link_sub_agent(parent_id, other_id)

    response = client.delete(
        f"/agents/{parent_id}/sub_agents/{child_id}", headers=headers
    )

    assert response.status_code == status.HTTP_204_NO_CONTENT
    session.expire_all()
    assert all(session.get(SubAgent, link_id) is None for link_id in removed)
    assert session.get(SubAgent, kept) is not None
    assert session.get(Agent, parent_id) is not None
    assert session.get(Agent, child_id) is not None


def test_agents_remove_sub_agent_it_does_not_call_is_not_found(
    session: Session,
    mock_admin: User,
    make_agent: Callable[..., Agent],
    mock_router: Router,
    client: TestClient,
):
    headers = make_auth_headers(mock_admin, session)
    parent_id = make_agent(router=mock_router, name="Gateway").id
    other_id = make_agent(router=mock_router, name="Other").id

    response = client.delete(
        f"/agents/{parent_id}/sub_agents/{other_id}", headers=headers
    )

    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert response.json()["detail"] == "The agent doesn't call that sub-agent"


def test_agents_remove_sub_agent_requires_admin(
    session: Session, mock_user: User, mock_agent: Agent, client: TestClient
):
    headers = make_auth_headers(mock_user, session)
    response = client.delete(
        f"/agents/{mock_agent.id}/sub_agents/{uuid.uuid4()}", headers=headers
    )
    assert response.status_code == status.HTTP_403_FORBIDDEN


##############################
# -- Router capability alignment
##############################


def test_agents_create_rejects_missing_router(
    session: Session,
    mock_admin: User,
    client: TestClient,
):
    headers = make_auth_headers(mock_admin, session)
    payload = make_agent_payload(uuid.uuid4())

    response = client.post(
        "/agents/", json=payload.model_dump(mode="json"), headers=headers
    )

    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_agents_update_rejects_missing_router(
    session: Session,
    mock_admin: User,
    mock_agent: Agent,
    client: TestClient,
):
    headers = make_auth_headers(mock_admin, session)

    response = client.patch(
        f"/agents/{mock_agent.id}",
        json={"router_id": str(uuid.uuid4())},
        headers=headers,
    )

    assert response.status_code == status.HTTP_404_NOT_FOUND


def test_agents_create_rejects_router_missing_required_capability(
    session: Session,
    mock_admin: User,
    client: TestClient,
    make_router: Callable[..., Router],
):
    router = make_router()
    headers = make_auth_headers(mock_admin, session)
    payload = make_agent_payload(router.id, Agent.InputType.IMAGETEXT)

    response = client.post(
        "/agents/", json=payload.model_dump(mode="json"), headers=headers
    )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert "VISION" in response.json()["detail"]


def test_agents_create_allows_vision_agent_on_vision_router(
    session: Session,
    mock_admin: User,
    client: TestClient,
    mock_vision_router: Router,
):
    headers = make_auth_headers(mock_admin, session)
    payload = make_agent_payload(
        mock_vision_router.id,
        Agent.InputType.IMAGETEXT,
    )

    response = client.post(
        "/agents/", json=payload.model_dump(mode="json"), headers=headers
    )

    assert response.status_code == status.HTTP_201_CREATED
    assert response.json()["input_type"] == Agent.InputType.IMAGETEXT.value


def test_agents_update_rejects_input_type_not_supported_by_router(
    session: Session,
    mock_admin: User,
    client: TestClient,
    make_agent: Callable[..., Agent],
    make_router: Callable[..., Router],
):
    router = make_router()
    agent = make_agent(router=router)
    headers = make_auth_headers(mock_admin, session)

    response = client.patch(
        f"/agents/{agent.id}",
        json={"input_type": Agent.InputType.IMAGETEXT.value},
        headers=headers,
    )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert "VISION" in response.json()["detail"]


def test_agents_update_rejects_router_missing_required_capability(
    session: Session,
    mock_admin: User,
    client: TestClient,
    make_agent: Callable[..., Agent],
    make_router: Callable[..., Router],
    mock_vision_router: Router,
):
    text_router = make_router()
    agent = make_agent(
        router=mock_vision_router,
        input_type=Agent.InputType.IMAGETEXT,
    )
    headers = make_auth_headers(mock_admin, session)

    response = client.patch(
        f"/agents/{agent.id}",
        json={"router_id": str(text_router.id)},
        headers=headers,
    )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert "VISION" in response.json()["detail"]


def test_agents_update_allows_compatible_router(
    session: Session,
    mock_admin: User,
    client: TestClient,
    make_agent: Callable[..., Agent],
    make_router: Callable[..., Router],
):
    first_router = make_router(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION]
    )
    second_router = make_router(
        capabilities=[Router.Capability.TEXT, Router.Capability.VISION]
    )
    agent = make_agent(
        router=first_router,
        input_type=Agent.InputType.IMAGETEXT,
    )
    headers = make_auth_headers(mock_admin, session)

    response = client.patch(
        f"/agents/{agent.id}",
        json={"router_id": str(second_router.id)},
        headers=headers,
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["router_id"] == str(second_router.id)


##############################
# -- Reasoning effort
##############################


def test_agents_create_accepts_reasoning_effort(
    session: Session, mock_admin: User, mock_router: Router, client: TestClient
):
    headers = make_auth_headers(mock_admin, session)
    payload = make_agent_payload(mock_router.id)
    payload.reasoning_effort = Agent.ReasoningEffort.XHIGH

    response = client.post(
        "/agents/", json=payload.model_dump(mode="json"), headers=headers
    )

    assert response.status_code == status.HTTP_201_CREATED
    assert response.json()["reasoning_effort"] == "xhigh"


def test_agents_create_rejects_unknown_reasoning_effort(
    session: Session, mock_admin: User, mock_router: Router, client: TestClient
):
    headers = make_auth_headers(mock_admin, session)
    payload = make_agent_payload(mock_router.id).model_dump(mode="json")
    payload["reasoning_effort"] = "extreme"

    response = client.post("/agents/", json=payload, headers=headers)

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_agents_patch_sets_and_clears_reasoning_effort(
    session: Session, mock_admin: User, mock_agent: Agent, client: TestClient
):
    headers = make_auth_headers(mock_admin, session)

    set_response = client.patch(
        f"/agents/{mock_agent.id}",
        json={"reasoning_effort": "medium"},
        headers=headers,
    )
    untouched_response = client.patch(
        f"/agents/{mock_agent.id}",
        json={"name": "Renamed Agent"},
        headers=headers,
    )
    cleared_response = client.patch(
        f"/agents/{mock_agent.id}",
        json={"reasoning_effort": None},
        headers=headers,
    )

    assert set_response.json()["reasoning_effort"] == "medium"
    assert untouched_response.json()["reasoning_effort"] == "medium"
    assert cleared_response.json()["reasoning_effort"] is None


def test_agents_reject_an_unknown_agent_type(
    mock_agent: Agent,
    mock_router: Router,
    admin_headers: Headers,
    client: TestClient,
):
    payload = make_agent_payload(mock_router.id).model_dump(mode="json")
    created = client.post(
        "/agents/", json=payload | {"type": "NotAType"}, headers=admin_headers
    )
    updated = client.patch(
        f"/agents/{mock_agent.id}", json={"type": "NotAType"}, headers=admin_headers
    )

    assert created.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY, created.text
    assert updated.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY, updated.text


##############################
# -- Arguments and output models as data
##############################

EVERY_TYPE = {
    "text": "str",
    "count": "int",
    "ratio": "float",
    "flag": "bool",
    "nothing": "None",
    "anything": "Any",
    "items": "list[int]",
    "loose_list": "list",
    "scores": "dict[str, float]",
    "loose_dict": "dict",
    "maybe": "str | None",
    "kind": "Literal['ui', 'data', 1, -2.5, True, None]",
}


def _fields(types: dict[str, str]) -> list[dict[str, str]]:
    return [
        {"name": name, "type": type_, "description": f"The {name}."}
        for name, type_ in types.items()
    ]


def test_agents_create_takes_every_field_type_and_returns_the_definitions(
    mock_router: Router, admin_headers: Headers, client: TestClient
):
    output_model = {
        "name": "Everything",
        "description": "Every type there is.",
        "fields": _fields(EVERY_TYPE),
    }
    arguments = [*_fields(EVERY_TYPE), _fields({"tries": "int"})[0] | {"default": 3}]
    payload = make_agent_payload(mock_router.id).model_dump(mode="json")

    created = client.post(
        "/agents/",
        json=payload | {"arguments": arguments, "output_model": output_model},
        headers=admin_headers,
    )

    assert created.status_code == status.HTTP_201_CREATED, created.text
    got = client.get(f"/agents/{created.json()['id']}", headers=admin_headers).json()
    assert got["arguments"] == arguments
    assert got["output_model"] == output_model


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"arguments": _fields({"when": "datetime"})}, "'when'"),
        ({"arguments": _fields({"pick": "Optional[str]"})}, "'pick'"),
        ({"arguments": _fields({"pair": "tuple[int, int]"})}, "'pair'"),
        ({"arguments": _fields({"_secret": "str"})}, "'_secret'"),
        ({"arguments": _fields({"run": "__import__('os')"})}, "'run'"),
        (
            {"arguments": [_fields({"k": "str"})[0] | {"json_type": "string"}]},
            "json_type",
        ),
        ({"arguments": _fields({"a": "str"}) * 2}, "'a' is defined more than once"),
        (
            {"arguments": [_fields({"n": "int"})[0] | {"default": "three"}]},
            "'n': default",
        ),
        (
            {"output_model": {"name": "Bad Name", "fields": []}},
            "'Bad Name'",
        ),
        (
            {"output_model": {"name": "Report", "fields": _fields({"x": "Report"})}},
            "'x'",
        ),
    ],
    ids=[
        "unknown-type",
        "optional",
        "tuple",
        "private-name",
        "eval",
        "unknown-key",
        "duplicate",
        "bad-default",
        "model-name",
        "nested-model",
    ],
)
def test_agents_reject_a_bad_definition_naming_the_field(
    mock_agent: Agent,
    mock_router: Router,
    admin_headers: Headers,
    client: TestClient,
    change: dict[str, Any],
    named: str,
):
    payload = make_agent_payload(mock_router.id).model_dump(mode="json")

    created = client.post("/agents/", json=payload | change, headers=admin_headers)
    updated = client.patch(
        f"/agents/{mock_agent.id}", json=change, headers=admin_headers
    )

    for response in (created, updated):
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        assert named in response.text, response.text


##############################
# -- Agent types
##############################

GUI_IGNORED = ["arguments", "input_type", "output_model", "tools", "sub_agents"]


@pytest.fixture
def vision_router(make_router: Callable[..., Router]) -> Router:
    return make_router(capabilities=[Router.Capability.TEXT, Router.Capability.VISION])


def _gui_payload(router: Router, **fields: Any) -> dict[str, Any]:
    payload = make_agent_payload(router.id).model_dump(mode="json")
    return (
        payload
        | {
            "type": AgentType.TextGuiAgent.value,
            "parser_path": UITARS_PARSER,
            "arguments": _fields({"task": "str"}),
        }
        | fields
    )


def test_a_plain_agent_ignores_no_field(
    mock_router: Router, admin_headers: Headers, client: TestClient
):
    payload = make_agent_payload(mock_router.id).model_dump(mode="json")

    created = client.post("/agents/", json=payload, headers=admin_headers)

    assert created.status_code == status.HTTP_201_CREATED, created.text
    assert created.json()["ignored_fields"] == []


def test_a_gui_agent_gets_the_gui_inputs_and_lists_the_fields_it_ignores(
    vision_router: Router, admin_headers: Headers, client: TestClient
):
    created = client.post(
        "/agents/", json=_gui_payload(vision_router), headers=admin_headers
    )

    assert created.status_code == status.HTTP_201_CREATED, created.text
    body = created.json()
    assert [field["field"] for field in body["ignored_fields"]] == GUI_IGNORED
    assert [a["name"] for a in body["arguments"]] == [
        "task",
        "variables",
        "ui_log",
        "errored_act",
        "model",
    ]
    assert body["input_type"] == Agent.InputType.IMAGETEXT.value
    assert body["parser_path"] == UITARS_PARSER
    # The stored agent has no ignored_fields; a read returns the agent alone.
    read = client.get(f"/agents/{body['id']}", headers=admin_headers).json()
    assert "ignored_fields" not in read
    assert read["arguments"] == body["arguments"]

    updated = client.patch(
        f"/agents/{body['id']}",
        json={"arguments": _fields({"other": "int"})},
        headers=admin_headers,
    )

    assert updated.status_code == status.HTTP_200_OK, updated.text
    assert updated.json()["arguments"] == body["arguments"]
    assert [f["field"] for f in updated.json()["ignored_fields"]] == GUI_IGNORED


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"parser_path": None}, "needs a parser_path"),
        ({"parser_path": "os:getcwd"}, "must name a module in"),
        ({"parser_path": f"{UITARS_PARSER}Missing"}, "has no attribute"),
        ({"type": AgentType.Agent.value}, "set it to null for Agent"),
        ({"type": AgentType.TooledGuiAgent.value}, "set it to null for TooledGuiAgent"),
    ],
)
def test_create_rejects_a_parser_path_its_type_cant_use(
    vision_router: Router,
    admin_headers: Headers,
    client: TestClient,
    fields: dict[str, Any],
    message: str,
):
    created = client.post(
        "/agents/", json=_gui_payload(vision_router, **fields), headers=admin_headers
    )

    assert created.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, created.text
    assert message in created.json()["detail"]


def test_update_rejects_a_parser_path_its_type_cant_use_and_keeps_the_agent(
    vision_router: Router,
    admin_headers: Headers,
    client: TestClient,
):
    agent_id = client.post(
        "/agents/", json=_gui_payload(vision_router), headers=admin_headers
    ).json()["id"]

    cleared = client.patch(
        f"/agents/{agent_id}", json={"parser_path": None}, headers=admin_headers
    )
    retyped = client.patch(
        f"/agents/{agent_id}",
        json={"type": AgentType.Agent.value},
        headers=admin_headers,
    )

    assert cleared.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, cleared.text
    assert "needs a parser_path" in cleared.json()["detail"]
    assert retyped.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, retyped.text
    read = client.get(f"/agents/{agent_id}", headers=admin_headers).json()
    assert (read["type"], read["parser_path"]) == ("TextGuiAgent", UITARS_PARSER)
