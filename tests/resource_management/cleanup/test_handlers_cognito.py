"""Tests for the Cognito user pool cleanup handler."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from botocore.exceptions import ClientError, EndpointConnectionError

import aws_bench.resource_management.cleanup.handlers.cognito as cognito_handler
from aws_bench.resource_management.ccapi.models import Resource
from aws_bench.resource_management.cleanup.handler_registry import PREPARE_REGISTRY
from aws_bench.resource_management.cleanup.models import HandlerStatus

_POOL_ID = "us-east-2_Example01"


def _session_with_cognito() -> tuple[MagicMock, MagicMock]:
    session = MagicMock()
    cognito = MagicMock()
    session.client.return_value = cognito
    return session, cognito


def _pool(domain: str | None = None, custom_domain: str | None = None) -> dict:
    pool: dict = {"Id": _POOL_ID}
    if domain:
        pool["Domain"] = domain
    if custom_domain:
        pool["CustomDomain"] = custom_domain
    return {"UserPool": pool}


def _error(code: str, op: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}}, op)


def _run(session):
    resource = Resource(type="AWS::Cognito::UserPool", identifier=_POOL_ID)
    return PREPARE_REGISTRY["AWS::Cognito::UserPool"](resource, session)


def test_handler_is_registered():
    assert "AWS::Cognito::UserPool" in PREPARE_REGISTRY


def test_no_domain_is_success_noop():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.return_value = _pool()
    result = _run(session)
    cognito.delete_user_pool_domain.assert_not_called()
    assert result.status == HandlerStatus.SUCCESS


def test_deletes_prefix_domain_then_succeeds():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.side_effect = [_pool(domain="my-app"), _pool()]
    result = _run(session)
    cognito.delete_user_pool_domain.assert_called_once_with(Domain="my-app", UserPoolId=_POOL_ID)
    assert result.status == HandlerStatus.SUCCESS


def test_deletes_custom_domain_then_succeeds():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.side_effect = [_pool(custom_domain="auth.example.com"), _pool()]
    result = _run(session)
    cognito.delete_user_pool_domain.assert_called_once_with(
        Domain="auth.example.com", UserPoolId=_POOL_ID
    )
    assert result.status == HandlerStatus.SUCCESS


def test_deletes_both_domains():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.side_effect = [
        _pool(domain="my-app", custom_domain="auth.example.com"),
        _pool(),
    ]
    result = _run(session)
    assert cognito.delete_user_pool_domain.call_count == 2
    cognito.delete_user_pool_domain.assert_any_call(Domain="my-app", UserPoolId=_POOL_ID)
    cognito.delete_user_pool_domain.assert_any_call(Domain="auth.example.com", UserPoolId=_POOL_ID)
    assert result.status == HandlerStatus.SUCCESS


def test_pool_not_found_is_skipped():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.side_effect = _error("ResourceNotFoundException", "DescribeUserPool")
    result = _run(session)
    cognito.delete_user_pool_domain.assert_not_called()
    assert result.status == HandlerStatus.SKIPPED


def test_domain_already_gone_is_success():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.side_effect = [_pool(domain="my-app"), _pool()]
    cognito.delete_user_pool_domain.side_effect = _error(
        "ResourceNotFoundException", "DeleteUserPoolDomain"
    )
    result = _run(session)
    assert result.status == HandlerStatus.SUCCESS


def test_pool_gone_while_waiting_is_success():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.side_effect = [
        _pool(domain="my-app"),
        _error("ResourceNotFoundException", "DescribeUserPool"),
    ]
    result = _run(session)
    assert result.status == HandlerStatus.SUCCESS


def test_describe_error_fails():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.side_effect = _error("AccessDeniedException", "DescribeUserPool")
    result = _run(session)
    cognito.delete_user_pool_domain.assert_not_called()
    assert result.status == HandlerStatus.FAILED


def test_describe_connection_error_fails():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.side_effect = EndpointConnectionError(endpoint_url="https://x")
    result = _run(session)
    assert result.status == HandlerStatus.FAILED


def test_delete_error_fails():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.return_value = _pool(domain="my-app")
    cognito.delete_user_pool_domain.side_effect = _error(
        "InvalidParameterException", "DeleteUserPoolDomain"
    )
    result = _run(session)
    assert result.status == HandlerStatus.FAILED


def test_domain_not_cleared_fails():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.return_value = _pool(custom_domain="auth.example.com")
    with (
        patch.object(cognito_handler, "_DOMAIN_DELETE_TIMEOUT", 0),
        patch.object(cognito_handler, "_DOMAIN_POLL_INTERVAL", 0),
    ):
        result = _run(session)
    assert result.status == HandlerStatus.FAILED


def _protected_pool(domain: str | None = None) -> dict:
    pool = _pool(domain=domain)
    pool["UserPool"]["DeletionProtection"] = "ACTIVE"
    return pool


def test_inactive_protection_is_not_updated():
    session, cognito = _session_with_cognito()
    pool = _pool()
    pool["UserPool"]["DeletionProtection"] = "INACTIVE"
    cognito.describe_user_pool.return_value = pool
    result = _run(session)
    cognito.update_user_pool.assert_not_called()
    assert result.status == HandlerStatus.SUCCESS


def test_turns_off_deletion_protection_without_domain():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.return_value = _protected_pool()
    result = _run(session)
    cognito.update_user_pool.assert_called_once_with(
        UserPoolId=_POOL_ID, DeletionProtection="INACTIVE"
    )
    cognito.delete_user_pool_domain.assert_not_called()
    assert result.status == HandlerStatus.SUCCESS


def test_turns_off_deletion_protection_then_deletes_domain():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.side_effect = [_protected_pool(domain="my-app"), _pool()]
    result = _run(session)
    cognito.update_user_pool.assert_called_once_with(
        UserPoolId=_POOL_ID, DeletionProtection="INACTIVE"
    )
    cognito.delete_user_pool_domain.assert_called_once_with(Domain="my-app", UserPoolId=_POOL_ID)
    assert result.status == HandlerStatus.SUCCESS


def test_protection_update_error_fails():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.return_value = _protected_pool(domain="my-app")
    cognito.update_user_pool.side_effect = _error("AccessDeniedException", "UpdateUserPool")
    result = _run(session)
    cognito.delete_user_pool_domain.assert_not_called()
    assert result.status == HandlerStatus.FAILED


def test_pool_gone_before_protection_update_is_skipped():
    session, cognito = _session_with_cognito()
    cognito.describe_user_pool.return_value = _protected_pool()
    cognito.update_user_pool.side_effect = _error("ResourceNotFoundException", "UpdateUserPool")
    result = _run(session)
    assert result.status == HandlerStatus.SKIPPED
