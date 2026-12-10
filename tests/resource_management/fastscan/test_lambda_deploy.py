"""Tests for the fast-scan Lambda deploy helper (zip packaging + idempotency)."""

from __future__ import annotations

import io
import zipfile
from unittest.mock import MagicMock

import pytest
import tenacity
from botocore.exceptions import ClientError

from aws_bench.exceptions import AWSBenchError
from aws_bench.resource_management.fastscan import lambda_deploy as dep


def _role_not_assumable_error() -> ClientError:
    """The botocore error create_function raises while the new role is still propagating."""
    return ClientError(
        {"Error": {"Code": "InvalidParameterValueException", "Message": "cannot be assumed"}},
        "CreateFunction",
    )


def _update_conflict_error() -> ClientError:
    """The botocore error an update call raises while another deploy holds the update slot."""
    return ClientError(
        {"Error": {"Code": "ResourceConflictException", "Message": "an update is in progress"}},
        "UpdateFunctionConfiguration",
    )


def _lam_mock() -> MagicMock:
    """A lambda-client mock with the exception classes the deploy path references."""
    lam = MagicMock()
    lam.exceptions.ResourceConflictException = type("ResourceConflictException", (Exception,), {})
    return lam


@pytest.fixture(autouse=True)
def _instant_backoff(mocker):
    """Neutralize the deploy's tenacity backoffs (create + update) so retry tests don't sleep."""
    for fn in (dep._create_function, dep._update_function):
        mocker.patch.object(fn.retry, "wait", tenacity.wait_none())  # type: ignore[attr-defined]


BOUNDARY_ARN = "arn:aws:iam::111111111111:policy/example-boundary"


@pytest.fixture(autouse=True)
def _no_boundary_env(monkeypatch):
    """Start every test with the boundary setting unset; tests that need it set it explicitly."""
    monkeypatch.delenv(dep.ROLE_BOUNDARY_ENV_VAR, raising=False)


def _client_error(code: str, operation: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}}, operation)


def _iam_mock(*, role_exists: bool, attached: list[str] | None = None) -> MagicMock:
    """An iam-client mock; ``role_exists`` toggles get_role between hit and NoSuchEntity.

    ``attached`` seeds list_attached_role_policies for the reconcile path (existing role).
    """
    iam = MagicMock()
    iam.exceptions.NoSuchEntityException = type("NoSuchEntityException", (Exception,), {})
    arn = {"Role": {"Arn": "arn:aws:iam::111111111111:role/x"}}
    if role_exists:
        iam.get_role.return_value = arn
    else:
        iam.get_role.side_effect = iam.exceptions.NoSuchEntityException()
        iam.create_role.return_value = arn
    iam.list_attached_role_policies.return_value = {
        "AttachedPolicies": [{"PolicyArn": a} for a in (attached or [])]
    }
    return iam


def test_build_zip_contains_handler_module():
    data = dep._build_zip()
    assert data  # non-empty
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
    assert any(n.endswith("fastscan/lambda_handler.py") for n in names)


def test_build_zip_ships_region_skip_module():
    """region_skip.py must ship in the closure: the handler imports it (via engine) at cold start.

    Omitting it kills every scan with a non-retryable LambdaScanFatal (there is no host fallback);
    this check catches that at build time instead.
    """
    with zipfile.ZipFile(io.BytesIO(dep._build_zip())) as zf:
        names = zf.namelist()
    assert any(n.endswith("fastscan/listers/region_skip.py") for n in names)


def test_shim_logger_enables_app_debug_but_keeps_sdk_loggers_quiet():
    """The in-Lambda logger shim raises the root to DEBUG yet suppresses the SDK loggers.

    Security-load-bearing: app DEBUG lines aid diagnosis in CloudWatch, but botocore/boto3 at
    DEBUG would log the SigV4 Authorization + X-Amz-Security-Token (the assumed member-account
    session token) and every list/describe body. The shim pins those to WARNING first, so the
    DEBUG root never reaches them (an explicit level stops isEnabledFor). Reordering or dropping
    a setLevel — which would leak the token — must fail here.
    """
    import logging
    import types

    src = dep._SHIM_FILES["logging/logger.py"]
    module = types.ModuleType("shim_logger")
    exec(compile(src, "<shim>", "exec"), module.__dict__)  # noqa: S102 — deploy-owned literal

    # Start from a non-DEBUG root so the assertion proves the shim raised it, not the ambient state.
    logging.getLogger().setLevel(logging.WARNING)
    try:
        app_logger = module.get_logger("fastscan")

        assert app_logger.isEnabledFor(logging.DEBUG)  # scan's own DEBUG lines reach CloudWatch
        assert not logging.getLogger("botocore").isEnabledFor(logging.DEBUG)  # token stays hidden
        assert not logging.getLogger("boto3").isEnabledFor(logging.DEBUG)
    finally:
        # Don't leave a DEBUG root behind for sibling tests in the same process.
        logging.getLogger().setLevel(logging.WARNING)
        logging.getLogger("botocore").setLevel(logging.NOTSET)
        logging.getLogger("boto3").setLevel(logging.NOTSET)


def test_ensure_deployed_creates_when_absent(mocker):
    lam = _lam_mock()
    iam = _iam_mock(role_exists=False)
    mocker.patch.object(dep, "_clients", return_value=(lam, iam))
    mocker.patch.object(dep, "_build_zip", return_value=b"zip")

    dep.ensure_deployed()

    iam.create_role.assert_called_once()
    lam.create_function.assert_called_once()
    # Created functions must be waited to Active before the same run invokes them.
    lam.get_waiter.assert_called_once_with("function_active_v2")
    lam.get_waiter.return_value.wait.assert_called_once()
    # Nothing to update on the create path.
    lam.update_function_code.assert_not_called()
    lam.update_function_configuration.assert_not_called()


def test_ensure_deployed_updates_code_and_config_when_function_exists(mocker):
    lam = _lam_mock()
    lam.create_function.side_effect = lam.exceptions.ResourceConflictException()
    iam = _iam_mock(role_exists=True)
    mocker.patch.object(dep, "_clients", return_value=(lam, iam))
    mocker.patch.object(dep, "_build_zip", return_value=b"zip")

    dep.ensure_deployed()

    # A re-run must reconcile BOTH the code and the configuration (timeout/memory/
    # runtime/handler/role) — update_function_code alone would silently ignore a
    # changed timeout/memory constant.
    lam.update_function_configuration.assert_called_once()
    lam.update_function_code.assert_called_once()
    cfg = lam.update_function_configuration.call_args.kwargs
    assert cfg["Timeout"] == dep.LAMBDA_FUNCTION_TIMEOUT_S
    assert cfg["MemorySize"] == dep.LAMBDA_MEMORY_MB
    assert cfg["Runtime"] == dep.LAMBDA_RUNTIME
    assert cfg["Handler"] == dep.LAMBDA_HANDLER


def test_ensure_deployed_reconciles_existing_role(mocker):
    """An existing role has its trust policy reset and unexpected managed policies detached.

    The role can assume the org access role org-wide, so the deploy must own its shape: an
    extra managed policy or a drifted trust policy is a privilege change to correct, not keep.
    """
    lam = _lam_mock()
    lam.create_function.side_effect = lam.exceptions.ResourceConflictException()
    # Role exists carrying an unexpected extra managed policy alongside basic-exec.
    iam = _iam_mock(
        role_exists=True,
        attached=[dep._BASIC_EXEC_ARN, "arn:aws:iam::aws:policy/ReadOnlyAccess"],
    )
    mocker.patch.object(dep, "_clients", return_value=(lam, iam))
    mocker.patch.object(dep, "_build_zip", return_value=b"zip")

    dep.ensure_deployed()

    # Trust policy is reset (not left as whatever the role drifted to).
    iam.update_assume_role_policy.assert_called_once()
    # The unexpected policy is detached; basic-exec (already attached) is not re-attached.
    iam.detach_role_policy.assert_called_once_with(
        RoleName=dep.LAMBDA_ROLE_NAME, PolicyArn="arn:aws:iam::aws:policy/ReadOnlyAccess"
    )
    iam.create_role.assert_not_called()


def test_ensure_deployed_waits_for_update_to_finish(mocker):
    lam = _lam_mock()
    lam.create_function.side_effect = lam.exceptions.ResourceConflictException()
    iam = _iam_mock(role_exists=True)
    mocker.patch.object(dep, "_clients", return_value=(lam, iam))
    mocker.patch.object(dep, "_build_zip", return_value=b"zip")

    dep.ensure_deployed()

    # Both updates settle via the updated-waiter (config change and code change
    # cannot be in flight simultaneously); the same run then invokes the function.
    # One waiter object, awaited twice — once after the config update, once after code.
    lam.get_waiter.assert_called_once_with("function_updated_v2")
    assert lam.get_waiter.return_value.wait.call_count == 2


def test_ensure_deployed_update_orders_config_wait_code_wait(mocker):
    """The update path fires config → wait → code → wait, in that order.

    A function holds only one update in flight, so updating code before the config
    update's waiter settles raises ResourceConflictException at deploy. Asserting the
    interleave (not just the call counts) locks the ordering the runtime requires.
    """
    lam = _lam_mock()
    lam.create_function.side_effect = lam.exceptions.ResourceConflictException()
    iam = _iam_mock(role_exists=True)
    mocker.patch.object(dep, "_clients", return_value=(lam, iam))
    mocker.patch.object(dep, "_build_zip", return_value=b"zip")

    dep.ensure_deployed()

    # All calls land on the one lam mock; filter to the update sequence and assert order.
    names = [
        c[0]
        for c in lam.mock_calls
        if c[0]
        in {
            "update_function_configuration",
            "update_function_code",
            "get_waiter().wait",
        }
    ]
    assert names == [
        "update_function_configuration",
        "get_waiter().wait",
        "update_function_code",
        "get_waiter().wait",
    ]


def test_ensure_deployed_retries_create_until_role_propagates(mocker):
    lam = _lam_mock()
    # First create attempt fails because the freshly-created role has not yet
    # propagated to Lambda's control plane; the second attempt succeeds.
    lam.create_function.side_effect = [_role_not_assumable_error(), None]
    iam = _iam_mock(role_exists=False)
    mocker.patch.object(dep, "_clients", return_value=(lam, iam))
    mocker.patch.object(dep, "_build_zip", return_value=b"zip")

    dep.ensure_deployed()

    assert lam.create_function.call_count == 2
    lam.get_waiter.assert_called_once_with("function_active_v2")


def test_ensure_deployed_gives_up_create_after_max_attempts(mocker):
    lam = _lam_mock()
    lam.create_function.side_effect = _role_not_assumable_error()
    iam = _iam_mock(role_exists=False)
    mocker.patch.object(dep, "_clients", return_value=(lam, iam))
    mocker.patch.object(dep, "_build_zip", return_value=b"zip")

    with pytest.raises(ClientError):
        dep.ensure_deployed()

    assert lam.create_function.call_count == dep._CREATE_ROLE_RETRY_ATTEMPTS


def test_ensure_deployed_does_not_retry_non_propagation_create_error(mocker):
    """A create error that isn't role-propagation propagates on the first attempt.

    The retry predicate matches ONLY InvalidParameterValueException (the transient
    "role cannot be assumed yet" signal). A different ClientError — e.g. AccessDenied —
    is a real failure; retrying it would waste four backoff cycles masking a config
    problem, so it must raise immediately without a second create_function call.
    """
    lam = _lam_mock()
    lam.create_function.side_effect = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "not authorized"}},
        "CreateFunction",
    )
    iam = _iam_mock(role_exists=False)
    mocker.patch.object(dep, "_clients", return_value=(lam, iam))
    mocker.patch.object(dep, "_build_zip", return_value=b"zip")

    with pytest.raises(ClientError, match="not authorized"):
        dep.ensure_deployed()

    assert lam.create_function.call_count == 1  # no retry on a non-propagation error


def test_ensure_deployed_retries_update_on_concurrent_conflict(mocker):
    """A loser's update, rejected with ResourceConflictException, backs off and retries."""
    lam = _lam_mock()
    # Route to the update path, then conflict once on the config update before it settles.
    lam.create_function.side_effect = lam.exceptions.ResourceConflictException()
    lam.update_function_configuration.side_effect = [_update_conflict_error(), None]
    iam = _iam_mock(role_exists=True)
    mocker.patch.object(dep, "_clients", return_value=(lam, iam))
    mocker.patch.object(dep, "_build_zip", return_value=b"zip")

    dep.ensure_deployed()

    assert lam.update_function_configuration.call_count == 2
    lam.update_function_code.assert_called_once()


def test_ensure_deployed_swallows_update_conflict_after_max_attempts(mocker):
    """A never-settling update conflict is swallowed after the bounded attempts, not raised.

    The function already exists and concurrent deploys push identical code/config, so once the
    retry ladder is exhausted the winner has left it in the shape we wanted — env_init proceeds
    instead of failing rather than halting the run.
    """
    lam = _lam_mock()
    lam.create_function.side_effect = lam.exceptions.ResourceConflictException()
    lam.update_function_configuration.side_effect = _update_conflict_error()
    iam = _iam_mock(role_exists=True)
    mocker.patch.object(dep, "_clients", return_value=(lam, iam))
    mocker.patch.object(dep, "_build_zip", return_value=b"zip")

    dep.ensure_deployed()  # must not raise

    assert lam.update_function_configuration.call_count == dep._UPDATE_CONFLICT_RETRY_ATTEMPTS
    lam.update_function_code.assert_not_called()  # never got past the wedged config update


def test_ensure_deployed_does_not_retry_non_conflict_update_error(mocker):
    """A non-conflict update error raises at once (predicate matches only the conflict code)."""
    lam = _lam_mock()
    lam.create_function.side_effect = lam.exceptions.ResourceConflictException()
    lam.update_function_configuration.side_effect = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "not authorized"}},
        "UpdateFunctionConfiguration",
    )
    iam = _iam_mock(role_exists=True)
    mocker.patch.object(dep, "_clients", return_value=(lam, iam))
    mocker.patch.object(dep, "_build_zip", return_value=b"zip")

    with pytest.raises(ClientError, match="not authorized"):
        dep.ensure_deployed()

    assert lam.update_function_configuration.call_count == 1  # no retry on a non-conflict error


@pytest.mark.parametrize("value", [None, "", " ", "\t\n "])
def test_boundary_setting_is_off_when_unset_empty_or_blank(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv(dep.ROLE_BOUNDARY_ENV_VAR, value)
    assert dep._boundary_arn_from_env() is None


@pytest.mark.parametrize(
    "arn",
    [
        BOUNDARY_ARN,
        "arn:aws:iam::111111111111:policy/some/path/boundary",
        "arn:aws-cn:iam::222222222222:policy/b",
        "arn:aws-us-gov:iam::222222222222:policy/team+a=b,c.d@e_f-g",
    ],
)
def test_boundary_setting_accepts_a_policy_arn(monkeypatch, arn):
    monkeypatch.setenv(dep.ROLE_BOUNDARY_ENV_VAR, f"  {arn} ")
    assert dep._boundary_arn_from_env() == arn


@pytest.mark.parametrize(
    "value",
    [
        "true",
        "false",
        "0",
        "1",
        "yes",
        "ture",
        "arn:aws:iam::111111111111:role/awsbench-fastscan-discovery-role",
        "arn:aws:iam::11111111111:policy/b",
        "arn:aws:iam::1111111111111:policy/b",
        "arn:aws:iam::11111111111a:policy/b",
        "arn:aws:iam:::policy/b",
        "arn:aws:iam::111111111111:policy/",
        "arn:aws:iam::111111111111:policy/b/",
        "arn:aws:iam::111111111111:policy/b trailing",
        "arn:aws:iam::111111111111:policy/b\nextra",
        "arn:aws:s3::111111111111:policy/b",
        "arn:aws:iam::aws:policy/ReadOnlyAccess",
    ],
)
def test_boundary_setting_rejects_anything_that_is_not_a_policy_arn(monkeypatch, value):
    monkeypatch.setenv(dep.ROLE_BOUNDARY_ENV_VAR, value)
    with pytest.raises(dep.RoleBoundaryError) as err:
        dep._boundary_arn_from_env()
    assert dep.ROLE_BOUNDARY_ENV_VAR in str(err.value)
    assert repr(value) in str(err.value)


def test_boundary_setting_error_shows_the_value_as_typed(monkeypatch):
    monkeypatch.setenv(dep.ROLE_BOUNDARY_ENV_VAR, "  TuRe ")
    with pytest.raises(dep.RoleBoundaryError, match=dep.ROLE_BOUNDARY_ENV_VAR) as err:
        dep._boundary_arn_from_env()
    assert "'  TuRe '" in str(err.value)


def test_a_leftover_true_value_fails_the_deploy_before_any_iam_write(mocker, monkeypatch):
    iam = _iam_mock(role_exists=False)
    with pytest.raises(dep.RoleBoundaryError):
        _deploy(mocker, monkeypatch, iam, flag="true")
    assert _write_calls(iam) == []
    iam.get_role.assert_not_called()


def _deploy(mocker, monkeypatch, iam, *, flag: str | None, function_exists=False) -> None:
    """Run ensure_deployed against ``iam`` with the boundary setting at ``flag``."""
    if flag is not None:
        monkeypatch.setenv(dep.ROLE_BOUNDARY_ENV_VAR, flag)
    lam = _lam_mock()
    if function_exists:
        lam.create_function.side_effect = lam.exceptions.ResourceConflictException()
    mocker.patch.object(dep, "_clients", return_value=(lam, iam))
    mocker.patch.object(dep, "_build_zip", return_value=b"zip")
    dep.ensure_deployed()


def _role_with_boundary(iam: MagicMock, boundary: str | None) -> None:
    role = {"Arn": "arn:aws:iam::111111111111:role/x"}
    if boundary:
        role["PermissionsBoundary"] = {"PermissionsBoundaryArn": boundary}  # type: ignore[assignment]
    iam.get_role.return_value = {"Role": role}


_IAM_WRITES = (
    "create_role",
    "update_assume_role_policy",
    "attach_role_policy",
    "detach_role_policy",
    "put_role_policy",
    "put_role_permissions_boundary",
    "delete_role_permissions_boundary",
)


def _write_calls(iam: MagicMock) -> list[str]:
    return [c[0] for c in iam.method_calls if c[0] in _IAM_WRITES]


def test_setting_unset_creates_the_role_without_a_boundary(mocker, monkeypatch):
    iam = _iam_mock(role_exists=False)

    _deploy(mocker, monkeypatch, iam, flag=None)

    iam.create_role.assert_called_once_with(
        RoleName=dep.LAMBDA_ROLE_NAME, AssumeRolePolicyDocument=dep._assume_role_policy()
    )
    assert _write_calls(iam) == ["create_role", "attach_role_policy", "put_role_policy"]


def test_setting_blank_leaves_an_existing_role_without_a_boundary(mocker, monkeypatch):
    iam = _iam_mock(role_exists=True)

    _deploy(mocker, monkeypatch, iam, flag="  ", function_exists=True)

    assert _write_calls(iam) == [
        "update_assume_role_policy",
        "attach_role_policy",
        "put_role_policy",
    ]


def test_disabling_after_enabling_leaves_the_boundary_attached(mocker, monkeypatch):
    """Off means the deploy stops managing the boundary; it never detaches one set earlier."""
    iam = _iam_mock(role_exists=True, attached=["arn:aws:iam::aws:policy/Extra"])
    _role_with_boundary(iam, BOUNDARY_ARN)

    _deploy(mocker, monkeypatch, iam, flag="", function_exists=True)

    iam.put_role_permissions_boundary.assert_not_called()
    iam.delete_role_permissions_boundary.assert_not_called()
    # The rest of the reconcile still happens as it does without the setting.
    assert _write_calls(iam) == [
        "update_assume_role_policy",
        "attach_role_policy",
        "detach_role_policy",
        "put_role_policy",
    ]


def test_setting_creates_the_role_with_the_boundary(mocker, monkeypatch):
    iam = _iam_mock(role_exists=False)

    _deploy(mocker, monkeypatch, iam, flag=BOUNDARY_ARN)

    iam.create_role.assert_called_once_with(
        RoleName=dep.LAMBDA_ROLE_NAME,
        AssumeRolePolicyDocument=dep._assume_role_policy(),
        PermissionsBoundary=BOUNDARY_ARN,
    )
    assert _write_calls(iam) == ["create_role", "attach_role_policy", "put_role_policy"]


def test_setting_sets_a_missing_boundary_before_any_other_write(mocker, monkeypatch):
    iam = _iam_mock(role_exists=True)

    _deploy(mocker, monkeypatch, iam, flag=BOUNDARY_ARN, function_exists=True)

    iam.put_role_permissions_boundary.assert_called_once_with(
        RoleName=dep.LAMBDA_ROLE_NAME, PermissionsBoundary=BOUNDARY_ARN
    )
    assert _write_calls(iam)[0] == "put_role_permissions_boundary"
    assert _write_calls(iam) == [
        "put_role_permissions_boundary",
        "update_assume_role_policy",
        "attach_role_policy",
        "put_role_policy",
    ]


def test_setting_does_not_rebind_a_role_that_already_has_the_boundary(mocker, monkeypatch):
    iam = _iam_mock(role_exists=True)
    _role_with_boundary(iam, BOUNDARY_ARN)

    _deploy(mocker, monkeypatch, iam, flag=BOUNDARY_ARN, function_exists=True)

    assert _write_calls(iam) == [
        "update_assume_role_policy",
        "attach_role_policy",
        "put_role_policy",
    ]


def test_setting_refuses_a_different_boundary_before_any_write(mocker, monkeypatch):
    other = "arn:aws:iam::111111111111:policy/stricter-boundary"
    iam = _iam_mock(role_exists=True, attached=["arn:aws:iam::aws:policy/Extra"])
    _role_with_boundary(iam, other)

    with pytest.raises(dep.RoleBoundaryError) as err:
        _deploy(mocker, monkeypatch, iam, flag=BOUNDARY_ARN, function_exists=True)

    message = str(err.value)
    assert other in message
    assert BOUNDARY_ARN in message
    assert dep.ROLE_BOUNDARY_ENV_VAR in message
    assert "detach" in message
    assert _write_calls(iam) == []


def test_role_boundary_error_is_an_aws_bench_error():
    assert issubclass(dep.RoleBoundaryError, AWSBenchError)


@pytest.mark.parametrize("code", ["NoSuchEntity", "InvalidInput", "AccessDenied"])
def test_setting_wraps_a_boundary_rejection_on_create(mocker, monkeypatch, code):
    """A role created without its boundary would be unbounded, so the deploy must fail."""
    iam = _iam_mock(role_exists=False)
    cause = _client_error(code, "CreateRole")
    iam.create_role.side_effect = cause

    with pytest.raises(dep.RoleBoundaryError) as err:
        _deploy(mocker, monkeypatch, iam, flag=BOUNDARY_ARN)

    assert err.value.__cause__ is cause
    for text in (
        dep.ROLE_BOUNDARY_ENV_VAR,
        BOUNDARY_ARN,
        "iam:PutRolePermissionsBoundary",
        "iam:CreateRole",
        "CreateRole: " + code,
    ):
        assert text in str(err.value)
    # The message must not assert the boundary is the cause: any CreateRole denial lands here.
    assert "may be" in str(err.value)
    assert "rejected the permissions boundary" not in str(err.value)
    assert iam.create_role.call_count == 1
    iam.attach_role_policy.assert_not_called()


@pytest.mark.parametrize("code", ["NoSuchEntity", "InvalidInput", "AccessDenied"])
def test_setting_wraps_a_boundary_rejection_on_put(mocker, monkeypatch, code):
    iam = _iam_mock(role_exists=True)
    cause = _client_error(code, "PutRolePermissionsBoundary")
    iam.put_role_permissions_boundary.side_effect = cause

    with pytest.raises(dep.RoleBoundaryError) as err:
        _deploy(mocker, monkeypatch, iam, flag=BOUNDARY_ARN, function_exists=True)

    assert err.value.__cause__ is cause
    for text in (dep.ROLE_BOUNDARY_ENV_VAR, BOUNDARY_ARN):
        assert text in str(err.value)
    # A missing boundary policy must not be mistaken for a missing role and routed to create_role.
    iam.create_role.assert_not_called()
    iam.update_assume_role_policy.assert_not_called()


def test_setting_leaves_other_iam_errors_unwrapped(mocker, monkeypatch):
    create = _iam_mock(role_exists=False)
    create.create_role.side_effect = _client_error("ServiceFailure", "CreateRole")
    with pytest.raises(ClientError):
        _deploy(mocker, monkeypatch, create, flag=BOUNDARY_ARN)

    put = _iam_mock(role_exists=True)
    put.put_role_permissions_boundary.side_effect = _client_error(
        "Throttling", "PutRolePermissionsBoundary"
    )
    with pytest.raises(ClientError):
        _deploy(mocker, monkeypatch, put, flag=BOUNDARY_ARN, function_exists=True)


def test_setting_unset_leaves_create_role_errors_unwrapped(mocker, monkeypatch):
    iam = _iam_mock(role_exists=False)
    iam.create_role.side_effect = _client_error("AccessDenied", "CreateRole")

    with pytest.raises(ClientError):
        _deploy(mocker, monkeypatch, iam, flag=None)


def test_no_such_entity_from_update_assume_role_policy_propagates_without_create_role(
    mocker, monkeypatch
):
    """Only get_role decides "role missing"; a later NoSuchEntity must not route to create_role."""
    iam = _iam_mock(role_exists=True)
    iam.update_assume_role_policy.side_effect = iam.exceptions.NoSuchEntityException()

    with pytest.raises(iam.exceptions.NoSuchEntityException):
        _deploy(mocker, monkeypatch, iam, flag=None, function_exists=True)

    iam.create_role.assert_not_called()
