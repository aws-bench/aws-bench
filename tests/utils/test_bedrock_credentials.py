"""Tests for aws_bench.utils.bedrock_credentials."""

import json
import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import boto3
import pytest
from botocore.exceptions import ClientError
from moto import mock_aws

from aws_bench.utils.bedrock_credentials import (
    IAM_USER_NAME,
    INFERENCE_POLICY_DOCUMENT,
    INFERENCE_POLICY_NAME,
    SSM_PARAMETER,
    BedrockCredentialError,
    TokenVerification,
    _delete_all_credentials,
    _ensure_iam_user,
    _find_reusable_credential,
    _get_token_from_ssm,
    _store_token_in_ssm,
    _verify_token,
    generate_bearer_token,
)

# ===========================================================================
# _ensure_iam_user
# ===========================================================================


def _no_such_entity(op: str) -> ClientError:
    return ClientError({"Error": {"Code": "NoSuchEntity", "Message": "not attached"}}, op)


def test_ensure_iam_user_creates_user():
    """A new user gets the inline inference policy, never AmazonBedrockFullAccess."""
    iam = MagicMock()
    iam.create_user.return_value = {}
    iam.detach_user_policy.side_effect = _no_such_entity("DetachUserPolicy")

    _ensure_iam_user(iam, IAM_USER_NAME)

    iam.create_user.assert_called_once_with(UserName=IAM_USER_NAME)
    iam.attach_user_policy.assert_not_called()
    iam.put_user_policy.assert_called_once()
    kwargs = iam.put_user_policy.call_args.kwargs
    assert kwargs["UserName"] == IAM_USER_NAME
    assert kwargs["PolicyName"] == INFERENCE_POLICY_NAME
    assert json.loads(kwargs["PolicyDocument"]) == INFERENCE_POLICY_DOCUMENT


def test_ensure_iam_user_raises_on_unexpected_error():
    """A CreateUser error other than EntityAlreadyExists is raised."""
    iam = MagicMock()
    iam.create_user.side_effect = ClientError(
        {"Error": {"Code": "ServiceFailure", "Message": "broken"}},
        "CreateUser",
    )

    with pytest.raises(ClientError):
        _ensure_iam_user(iam, IAM_USER_NAME)

    iam.put_user_policy.assert_not_called()


def test_ensure_iam_user_puts_inline_policy_before_detaching_legacy():
    """The key must never be left with no invoke permission during migration."""
    iam = MagicMock()
    iam.create_user.return_value = {}

    _ensure_iam_user(iam, IAM_USER_NAME)

    names = [c[0] for c in iam.mock_calls]
    assert names.index("put_user_policy") < names.index("detach_user_policy")
    iam.detach_user_policy.assert_called_once_with(
        UserName=IAM_USER_NAME, PolicyArn="arn:aws:iam::aws:policy/AmazonBedrockFullAccess"
    )


def test_ensure_iam_user_reraises_unexpected_detach_error():
    """An unexpected detach error is raised as it is, not ignored."""
    iam = MagicMock()
    iam.create_user.return_value = {}
    iam.detach_user_policy.side_effect = ClientError(
        {"Error": {"Code": "ServiceFailure", "Message": "broken"}}, "DetachUserPolicy"
    )

    with pytest.raises(ClientError):
        _ensure_iam_user(iam, IAM_USER_NAME)


def test_ensure_iam_user_denied_put_names_the_missing_action():
    """A denied PutUserPolicy fails with a message that names the action to grant."""
    iam = MagicMock()
    iam.create_user.return_value = {}
    iam.put_user_policy.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "denied"}}, "PutUserPolicy"
    )

    with pytest.raises(BedrockCredentialError, match="iam:PutUserPolicy"):
        _ensure_iam_user(iam, IAM_USER_NAME)

    iam.detach_user_policy.assert_not_called()


def test_ensure_iam_user_denied_detach_names_the_missing_action():
    """A denied detach fails, and the message says what to grant or do by hand."""
    iam = MagicMock()
    iam.create_user.return_value = {}
    iam.detach_user_policy.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "denied"}}, "DetachUserPolicy"
    )

    with pytest.raises(BedrockCredentialError) as excinfo:
        _ensure_iam_user(iam, IAM_USER_NAME)

    assert "iam:DetachUserPolicy" in str(excinfo.value)
    assert "AmazonBedrockFullAccess" in str(excinfo.value)


def test_ensure_iam_user_warns_about_other_policies(caplog):
    """Other policies on the user are named in a warning (they reach the agent)."""
    iam = MagicMock()
    iam.create_user.return_value = {}
    iam.detach_user_policy.side_effect = _no_such_entity("DetachUserPolicy")

    def paginator(name):
        pages = {
            "list_attached_user_policies": [
                {"AttachedPolicies": [{"PolicyArn": "arn:aws:iam::aws:policy/AdministratorAccess"}]}
            ],
            "list_user_policies": [{"PolicyNames": [INFERENCE_POLICY_NAME, "operator-extra"]}],
            "list_groups_for_user": [{"Groups": [{"GroupName": "admins"}]}],
        }[name]
        pg = MagicMock()
        pg.paginate.return_value = pages
        return pg

    iam.get_paginator.side_effect = paginator

    with caplog.at_level(logging.WARNING):
        _ensure_iam_user(iam, IAM_USER_NAME)

    listed = caplog.text.split(f"besides {INFERENCE_POLICY_NAME}: ", 1)[1].split(". ", 1)[0]
    assert "group:admins" in listed
    assert "arn:aws:iam::aws:policy/AdministratorAccess" in listed
    assert "operator-extra" in listed
    assert INFERENCE_POLICY_NAME not in listed


def test_ensure_iam_user_continues_when_policy_listing_is_denied(caplog):
    """A denied list call in the warning step logs a warning and does not fail."""
    iam = MagicMock()
    iam.create_user.return_value = {}
    iam.detach_user_policy.side_effect = _no_such_entity("DetachUserPolicy")
    iam.get_paginator.return_value.paginate.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "denied"}}, "ListAttachedUserPolicies"
    )

    with caplog.at_level(logging.WARNING):
        _ensure_iam_user(iam, IAM_USER_NAME)

    iam.put_user_policy.assert_called_once()
    assert "Could not check IAM user" in caplog.text
    assert "AccessDenied" in caplog.text


@mock_aws
def test_ensure_iam_user_migrates_legacy_user_in_moto():
    """End to end: a legacy user ends with no managed policy and only the inline one."""
    iam = boto3.client("iam", region_name="us-east-1")
    # moto does not ship AmazonBedrockFullAccess; stand in a policy with the same role.
    legacy_arn = iam.create_policy(
        PolicyName="AmazonBedrockFullAccess",
        PolicyDocument=json.dumps(
            {
                "Version": "2012-10-17",
                "Statement": [{"Effect": "Allow", "Action": "bedrock:*", "Resource": "*"}],
            }
        ),
    )["Policy"]["Arn"]
    iam.create_user(UserName=IAM_USER_NAME)
    iam.attach_user_policy(UserName=IAM_USER_NAME, PolicyArn=legacy_arn)

    with patch("aws_bench.utils.bedrock_credentials.LEGACY_POLICY_ARN", legacy_arn):
        _ensure_iam_user(iam, IAM_USER_NAME)

    assert iam.list_attached_user_policies(UserName=IAM_USER_NAME)["AttachedPolicies"] == []
    assert iam.list_user_policies(UserName=IAM_USER_NAME)["PolicyNames"] == [INFERENCE_POLICY_NAME]
    stored = iam.get_user_policy(UserName=IAM_USER_NAME, PolicyName=INFERENCE_POLICY_NAME)
    assert stored["PolicyDocument"] == INFERENCE_POLICY_DOCUMENT
    # Idempotent: a second run (legacy policy already gone) does not fail.
    with patch("aws_bench.utils.bedrock_credentials.LEGACY_POLICY_ARN", legacy_arn):
        _ensure_iam_user(iam, IAM_USER_NAME)
    assert iam.list_user_policies(UserName=IAM_USER_NAME)["PolicyNames"] == [INFERENCE_POLICY_NAME]


def test_inference_policy_is_exactly_the_reviewed_grant():
    """Any widening of an action or a resource must fail this test.

    Pairs are (action, resource). The reviewed grant is inference, token
    counting and read-only model metadata only.
    """
    fm = "arn:aws:bedrock:*::foundation-model/*"
    expected = {
        ("bedrock:CallWithBearerToken", "*"),
        ("bedrock-mantle:CallWithBearerToken", "*"),
        *(
            (a, r)
            for a in ("bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream")
            for r in (
                fm,
                "arn:aws:bedrock:*:*:inference-profile/*",
                "arn:aws:bedrock:*:*:application-inference-profile/*",
            )
        ),
        ("bedrock:CountTokens", fm),
        ("bedrock:GetFoundationModel", "*"),
        ("bedrock:ListFoundationModels", "*"),
        ("bedrock:GetInferenceProfile", "*"),
        ("bedrock:ListInferenceProfiles", "*"),
        *(
            (a, "arn:aws:bedrock-mantle:*:*:project/*")
            for a in (
                "bedrock-mantle:CreateInference",
                "bedrock-mantle:CountTokens",
                "bedrock-mantle:GetModel",
                "bedrock-mantle:ListModels",
            )
        ),
    }
    actual = set()
    for stmt in INFERENCE_POLICY_DOCUMENT["Statement"]:
        assert stmt["Effect"] == "Allow"
        assert set(stmt) <= {"Sid", "Effect", "Action", "Resource"}, stmt
        acts = [stmt["Action"]] if isinstance(stmt["Action"], str) else stmt["Action"]
        ress = [stmt["Resource"]] if isinstance(stmt["Resource"], str) else stmt["Resource"]
        actual.update((a, r) for a in acts for r in ress)
    assert actual == expected


# ===========================================================================
# _find_reusable_credential
# ===========================================================================


def test_find_reusable_credential_active_not_expiring():
    """Test finding a valid active credential."""
    future = datetime.now(timezone.utc) + timedelta(days=10)
    creds = [{"Status": "Active", "ExpirationDate": future, "ServiceSpecificCredentialId": "id1"}]

    result = _find_reusable_credential(creds, min_remaining_days=1)
    assert result is not None
    assert result["ServiceSpecificCredentialId"] == "id1"


def test_find_reusable_credential_expiring_soon():
    """Test that expiring credential is not reusable."""
    soon = datetime.now(timezone.utc) + timedelta(hours=12)
    creds = [{"Status": "Active", "ExpirationDate": soon, "ServiceSpecificCredentialId": "id1"}]

    result = _find_reusable_credential(creds, min_remaining_days=1)
    assert result is None


def test_find_reusable_credential_inactive():
    """Test that inactive credentials are skipped."""
    future = datetime.now(timezone.utc) + timedelta(days=10)
    creds = [{"Status": "Inactive", "ExpirationDate": future, "ServiceSpecificCredentialId": "id1"}]

    result = _find_reusable_credential(creds, min_remaining_days=1)
    assert result is None


def test_find_reusable_credential_empty_list():
    """Test with no credentials."""
    result = _find_reusable_credential([], min_remaining_days=1)
    assert result is None


# ===========================================================================
# _get_token_from_ssm / _store_token_in_ssm
# ===========================================================================


@mock_aws
def test_get_token_from_ssm_not_found():
    """Test SSM parameter not found returns None."""
    session = boto3.Session(region_name="us-east-1")
    ssm = session.client("ssm")

    result = _get_token_from_ssm(ssm, "/nonexistent/param")
    assert result is None


@mock_aws
def test_store_and_get_token_from_ssm():
    """Test storing and retrieving a token from SSM."""
    session = boto3.Session(region_name="us-east-1")
    ssm = session.client("ssm")

    _store_token_in_ssm(ssm, SSM_PARAMETER, "my-secret-token")
    result = _get_token_from_ssm(ssm, SSM_PARAMETER)

    assert result == "my-secret-token"


@mock_aws
def test_store_token_overwrites():
    """Test that storing a token overwrites existing value."""
    session = boto3.Session(region_name="us-east-1")
    ssm = session.client("ssm")

    _store_token_in_ssm(ssm, SSM_PARAMETER, "old-token")
    _store_token_in_ssm(ssm, SSM_PARAMETER, "new-token")

    result = _get_token_from_ssm(ssm, SSM_PARAMETER)
    assert result == "new-token"


# ===========================================================================
# _delete_all_credentials
# ===========================================================================


def test_delete_all_credentials():
    """Test deleting all service-specific credentials."""
    creds = [
        {"ServiceSpecificCredentialId": "cred-1"},
        {"ServiceSpecificCredentialId": "cred-2"},
    ]

    mock_iam = MagicMock()
    _delete_all_credentials(mock_iam, IAM_USER_NAME, creds)

    mock_iam.delete_service_specific_credential.assert_any_call(
        UserName=IAM_USER_NAME, ServiceSpecificCredentialId="cred-1"
    )
    mock_iam.delete_service_specific_credential.assert_any_call(
        UserName=IAM_USER_NAME, ServiceSpecificCredentialId="cred-2"
    )
    assert mock_iam.delete_service_specific_credential.call_count == 2


# ===========================================================================
# _verify_token
# ===========================================================================


@patch("aws_bench.utils.bedrock_credentials.urllib.request.urlopen")
def test_verify_token_success(mock_urlopen):
    """Test token verification succeeds on 200."""
    mock_response = MagicMock()
    mock_response.status = 200
    mock_response.__enter__ = lambda s: s
    mock_response.__exit__ = MagicMock(return_value=False)
    mock_urlopen.return_value = mock_response

    assert _verify_token("test-key", retries=1) is TokenVerification.VALID


@patch("aws_bench.utils.bedrock_credentials.urllib.request.urlopen")
def test_verify_token_403_retries(mock_urlopen):
    """Test token verification retries on 403 and reports INVALID after budget."""
    import urllib.error
    from http.client import HTTPMessage

    mock_urlopen.side_effect = urllib.error.HTTPError(
        url="", code=403, msg="Forbidden", hdrs=HTTPMessage(), fp=None
    )

    with patch("aws_bench.utils.bedrock_credentials.time.sleep"):
        result = _verify_token("test-key", retries=2, delay=0)

    assert result is TokenVerification.INVALID
    assert mock_urlopen.call_count == 2


@patch("aws_bench.utils.bedrock_credentials.urllib.request.urlopen")
def test_verify_token_429_is_indeterminate(mock_urlopen):
    """A throttled probe (HTTP 429) is retried and reported INDETERMINATE, never INVALID."""
    import urllib.error
    from http.client import HTTPMessage

    mock_urlopen.side_effect = urllib.error.HTTPError(
        url="", code=429, msg="Too Many Requests", hdrs=HTTPMessage(), fp=None
    )

    with patch("aws_bench.utils.bedrock_credentials.time.sleep"):
        result = _verify_token("test-key", retries=3, delay=0)

    assert result is TokenVerification.INDETERMINATE
    assert mock_urlopen.call_count == 3


@patch("aws_bench.utils.bedrock_credentials.urllib.request.urlopen")
def test_verify_token_network_error(mock_urlopen):
    """Test token verification reports INDETERMINATE on network errors."""
    mock_urlopen.side_effect = OSError("Connection refused")

    result = _verify_token("test-key", retries=1)
    assert result is TokenVerification.INDETERMINATE


# ===========================================================================
# generate_bearer_token
# ===========================================================================


@mock_aws
@patch("aws_bench.utils.bedrock_credentials._ensure_iam_user")
@patch("aws_bench.utils.bedrock_credentials._get_existing_credentials", return_value=[])
def test_generate_bearer_token_creates_new(mock_get_creds, mock_ensure):
    """Test generating a fresh bearer token when none exists."""
    session = boto3.Session(region_name="us-east-1")

    fake_cred_response = {
        "ServiceSpecificCredential": {
            "ServiceSpecificCredentialId": "cred-123",
            "ServiceCredentialSecret": "new-secret-key",
        }
    }

    original_client = session.client

    def _patched_client(svc, **kw):
        if svc == "iam":
            mock_iam = MagicMock()
            mock_iam.create_service_specific_credential.return_value = fake_cred_response
            return mock_iam
        return original_client(svc, **kw)

    with (
        patch("aws_bench.utils.bedrock_credentials.boto3.Session", return_value=session),
        patch.object(session, "client", side_effect=_patched_client),
    ):
        token = generate_bearer_token(no_verify=True)

    assert token == "new-secret-key"


@mock_aws
@patch("aws_bench.utils.bedrock_credentials._ensure_iam_user")
@patch("aws_bench.utils.bedrock_credentials._get_existing_credentials", return_value=[])
def test_generate_bearer_token_reuses_cached(mock_get_creds, mock_ensure):
    """Test that cached token from SSM is reused when valid."""
    session = boto3.Session(region_name="us-east-1")
    ssm = session.client("ssm")

    ssm.put_parameter(Name=SSM_PARAMETER, Value="cached-token", Type="SecureString", Overwrite=True)

    with patch("aws_bench.utils.bedrock_credentials.boto3.Session", return_value=session):
        token = generate_bearer_token(no_verify=True)

    assert token == "cached-token"
    # The policy update must run even when the cached key is reused.
    mock_ensure.assert_called_once()


@mock_aws
@patch("aws_bench.utils.bedrock_credentials._get_existing_credentials")
@patch("aws_bench.utils.bedrock_credentials._ensure_iam_user")
@patch("aws_bench.utils.bedrock_credentials.urllib.request.urlopen")
@patch("aws_bench.utils.bedrock_credentials.time.sleep")
def test_generate_bearer_token_reuses_cached_token_that_403s_once(
    mock_sleep, mock_urlopen, mock_ensure, mock_get_creds
):
    """A cached token rejected once, then accepted, is reused without rotating."""
    import urllib.error
    from http.client import HTTPMessage

    # Arrange: a live credential on the account plus a cached token in SSM — the
    # state in which rotating would delete a credential that is still good.
    mock_get_creds.return_value = [
        {
            "Status": "Active",
            "ServiceSpecificCredentialId": "cred-live",
            "ExpirationDate": datetime.now(timezone.utc) + timedelta(days=29),
        }
    ]
    session = boto3.Session(region_name="us-east-1")
    ssm = session.client("ssm")
    ssm.put_parameter(Name=SSM_PARAMETER, Value="cached-token", Type="SecureString", Overwrite=True)

    accepted = MagicMock()
    accepted.status = 200
    accepted.__enter__ = lambda s: s
    accepted.__exit__ = MagicMock(return_value=False)
    mock_urlopen.side_effect = [
        urllib.error.HTTPError(url="", code=403, msg="Forbidden", hdrs=HTTPMessage(), fp=None),
        accepted,
    ]

    mock_iam = MagicMock()
    original_client = session.client

    def _patched_client(svc, **kw):
        return mock_iam if svc == "iam" else original_client(svc, **kw)

    # Act
    with (
        patch("aws_bench.utils.bedrock_credentials.boto3.Session", return_value=session),
        patch.object(session, "client", side_effect=_patched_client),
    ):
        token = generate_bearer_token()

    # Assert
    assert token == "cached-token"
    assert mock_urlopen.call_count == 2
    mock_iam.create_service_specific_credential.assert_not_called()
    mock_iam.delete_service_specific_credential.assert_not_called()


@mock_aws
@patch("aws_bench.utils.bedrock_credentials._ensure_iam_user")
@patch("aws_bench.utils.bedrock_credentials._get_existing_credentials", return_value=[])
@patch(
    "aws_bench.utils.bedrock_credentials._verify_token",
    return_value=TokenVerification.INVALID,
)
def test_generate_bearer_token_rotates_when_verification_fails(
    mock_verify, mock_get_creds, mock_ensure
):
    """A cached token rejected with a hard 403 rotates; an unusable new key raises."""
    session = boto3.Session(region_name="us-east-1")
    ssm = session.client("ssm")

    ssm.put_parameter(Name=SSM_PARAMETER, Value="stale-token", Type="SecureString", Overwrite=True)

    fake_cred_response = {
        "ServiceSpecificCredential": {
            "ServiceSpecificCredentialId": "cred-new",
            "ServiceCredentialSecret": "new-key",
        }
    }
    original_client = session.client

    def _patched_client(svc, **kw):
        if svc == "iam":
            mock_iam = MagicMock()
            mock_iam.create_service_specific_credential.return_value = fake_cred_response
            return mock_iam
        return original_client(svc, **kw)

    with (
        patch("aws_bench.utils.bedrock_credentials.boto3.Session", return_value=session),
        patch.object(session, "client", side_effect=_patched_client),
    ):
        with pytest.raises(BedrockCredentialError, match="New token failed verification"):
            generate_bearer_token(force=False)


@mock_aws
@patch("aws_bench.utils.bedrock_credentials._ensure_iam_user")
@patch("aws_bench.utils.bedrock_credentials._get_existing_credentials")
@patch("aws_bench.utils.bedrock_credentials.urllib.request.urlopen")
@patch("aws_bench.utils.bedrock_credentials.time.sleep")
def test_generate_bearer_token_transient_verify_does_not_rotate(
    mock_sleep, mock_urlopen, mock_get_creds, mock_ensure
):
    """The incident regression: a throttled (429) verify must NOT rotate the shared key.

    A live credential exists and a cached token is in SSM. The verification probe
    is throttled on every attempt (HTTP 429). The cached token must be reused
    as-is, with no credential minted and none deleted — otherwise every
    concurrent run holding this key gets 403'd.
    """
    import urllib.error
    from http.client import HTTPMessage

    mock_get_creds.return_value = [
        {
            "Status": "Active",
            "ServiceSpecificCredentialId": "cred-live",
            "ExpirationDate": datetime.now(timezone.utc) + timedelta(days=29),
        }
    ]
    session = boto3.Session(region_name="us-east-1")
    ssm = session.client("ssm")
    ssm.put_parameter(Name=SSM_PARAMETER, Value="cached-token", Type="SecureString", Overwrite=True)

    mock_urlopen.side_effect = urllib.error.HTTPError(
        url="", code=429, msg="Too Many Requests", hdrs=HTTPMessage(), fp=None
    )

    mock_iam = MagicMock()
    original_client = session.client

    def _patched_client(svc, **kw):
        return mock_iam if svc == "iam" else original_client(svc, **kw)

    with (
        patch("aws_bench.utils.bedrock_credentials.boto3.Session", return_value=session),
        patch.object(session, "client", side_effect=_patched_client),
    ):
        token = generate_bearer_token()

    assert token == "cached-token"
    mock_iam.create_service_specific_credential.assert_not_called()
    mock_iam.delete_service_specific_credential.assert_not_called()


@mock_aws
@patch("aws_bench.utils.bedrock_credentials._ensure_iam_user")
@patch("aws_bench.utils.bedrock_credentials._get_existing_credentials")
@patch("aws_bench.utils.bedrock_credentials._store_token_in_ssm")
@patch("aws_bench.utils.bedrock_credentials._verify_token")
def test_rotation_keeps_old_credential_until_new_verified(
    mock_verify, mock_store, mock_get_creds, mock_ensure
):
    """Graceful rotation: mint + verify + store the new key BEFORE deleting the old one."""
    # Cached token is hard-rejected (INVALID) → rotate; the new key verifies VALID.
    mock_verify.side_effect = [TokenVerification.INVALID, TokenVerification.VALID]
    mock_get_creds.return_value = [
        {
            "Status": "Active",
            "ServiceSpecificCredentialId": "cred-old",
            "ExpirationDate": datetime.now(timezone.utc) + timedelta(days=29),
        }
    ]

    session = boto3.Session(region_name="us-east-1")
    ssm = session.client("ssm")
    ssm.put_parameter(Name=SSM_PARAMETER, Value="cached-token", Type="SecureString", Overwrite=True)

    calls: list = []
    fake_cred_response = {
        "ServiceSpecificCredential": {
            "ServiceSpecificCredentialId": "cred-new",
            "ServiceCredentialSecret": "new-key",
        }
    }
    mock_iam = MagicMock()

    def _create(**_kw):
        calls.append("create")
        return fake_cred_response

    def _delete(**kw):
        calls.append(("delete", kw["ServiceSpecificCredentialId"]))

    mock_iam.create_service_specific_credential.side_effect = _create
    mock_iam.delete_service_specific_credential.side_effect = _delete
    mock_store.side_effect = lambda *a, **k: calls.append("store")

    original_client = session.client

    def _patched_client(svc, **kw):
        return mock_iam if svc == "iam" else original_client(svc, **kw)

    with (
        patch("aws_bench.utils.bedrock_credentials.boto3.Session", return_value=session),
        patch.object(session, "client", side_effect=_patched_client),
    ):
        token = generate_bearer_token()

    assert token == "new-key"
    # The old credential is deleted, but only after the new key was minted and
    # stored — and it is the OLD id that gets deleted, never the new one.
    assert calls == ["create", "store", ("delete", "cred-old")]


@mock_aws
@patch("aws_bench.utils.bedrock_credentials._ensure_iam_user")
@patch("aws_bench.utils.bedrock_credentials._get_existing_credentials")
@patch(
    "aws_bench.utils.bedrock_credentials._verify_token",
    return_value=TokenVerification.INVALID,
)
def test_rotation_without_reclaim_slot_errors_when_slots_full(
    mock_verify, mock_get_creds, mock_ensure
):
    """With both slots full and no --reclaim-slot, rotation refuses instead of deleting."""
    now = datetime.now(timezone.utc)
    mock_get_creds.return_value = [
        {
            "Status": "Active",
            "ServiceSpecificCredentialId": "cred-a",
            "ExpirationDate": now + timedelta(days=3),
        },
        {
            "Status": "Active",
            "ServiceSpecificCredentialId": "cred-b",
            "ExpirationDate": now + timedelta(days=29),
        },
    ]
    session = boto3.Session(region_name="us-east-1")
    ssm = session.client("ssm")
    ssm.put_parameter(Name=SSM_PARAMETER, Value="bad-token", Type="SecureString", Overwrite=True)

    mock_iam = MagicMock()
    original_client = session.client

    def _patched_client(svc, **kw):
        return mock_iam if svc == "iam" else original_client(svc, **kw)

    with (
        patch("aws_bench.utils.bedrock_credentials.boto3.Session", return_value=session),
        patch.object(session, "client", side_effect=_patched_client),
    ):
        with pytest.raises(BedrockCredentialError, match="--reclaim-slot"):
            generate_bearer_token()

    # Nothing destructive happened: no slot freed, no new credential minted.
    mock_iam.delete_service_specific_credential.assert_not_called()
    mock_iam.create_service_specific_credential.assert_not_called()


@mock_aws
@patch("aws_bench.utils.bedrock_credentials._ensure_iam_user")
@patch("aws_bench.utils.bedrock_credentials._get_existing_credentials")
@patch("aws_bench.utils.bedrock_credentials._store_token_in_ssm")
@patch("aws_bench.utils.bedrock_credentials._verify_token")
def test_rotation_with_reclaim_slot_frees_soonest_to_expire(
    mock_verify, mock_store, mock_get_creds, mock_ensure
):
    """With --reclaim-slot, a full-slot rotation frees the soonest-to-expire credential first."""
    mock_verify.side_effect = [TokenVerification.INVALID, TokenVerification.VALID]
    now = datetime.now(timezone.utc)
    mock_get_creds.return_value = [
        {
            "Status": "Active",
            "ServiceSpecificCredentialId": "cred-late",
            "ExpirationDate": now + timedelta(days=29),
        },
        {
            "Status": "Active",
            "ServiceSpecificCredentialId": "cred-soon",
            "ExpirationDate": now + timedelta(days=3),
        },
    ]
    session = boto3.Session(region_name="us-east-1")
    ssm = session.client("ssm")
    ssm.put_parameter(Name=SSM_PARAMETER, Value="bad-token", Type="SecureString", Overwrite=True)

    calls: list = []
    fake_cred_response = {
        "ServiceSpecificCredential": {
            "ServiceSpecificCredentialId": "cred-new",
            "ServiceCredentialSecret": "new-key",
        }
    }
    mock_iam = MagicMock()
    mock_iam.create_service_specific_credential.side_effect = lambda **_k: (
        calls.append("create"),
        fake_cred_response,
    )[1]
    mock_iam.delete_service_specific_credential.side_effect = lambda **k: calls.append(
        ("delete", k["ServiceSpecificCredentialId"])
    )
    mock_store.side_effect = lambda *a, **k: calls.append("store")

    original_client = session.client

    def _patched_client(svc, **kw):
        return mock_iam if svc == "iam" else original_client(svc, **kw)

    with (
        patch("aws_bench.utils.bedrock_credentials.boto3.Session", return_value=session),
        patch.object(session, "client", side_effect=_patched_client),
    ):
        token = generate_bearer_token(reclaim_slot=True)

    assert token == "new-key"
    # Soonest-to-expire is freed FIRST (before minting); the other old credential
    # is retired only after the new key is minted and stored.
    assert calls == [
        ("delete", "cred-soon"),
        "create",
        "store",
        ("delete", "cred-late"),
    ]


@mock_aws
@patch("aws_bench.utils.bedrock_credentials._ensure_iam_user")
@patch("aws_bench.utils.bedrock_credentials._get_existing_credentials", return_value=[])
@patch("aws_bench.utils.bedrock_credentials._delete_all_credentials")
def test_generate_bearer_token_force_recreates(mock_delete, mock_get_creds, mock_ensure):
    """Test --force deletes existing and creates fresh."""
    session = boto3.Session(region_name="us-east-1")
    ssm = session.client("ssm")

    ssm.put_parameter(Name=SSM_PARAMETER, Value="old-token", Type="SecureString", Overwrite=True)

    fake_cred_response = {
        "ServiceSpecificCredential": {
            "ServiceSpecificCredentialId": "cred-new",
            "ServiceCredentialSecret": "fresh-key",
        }
    }
    original_client = session.client

    def _patched_client(svc, **kw):
        if svc == "iam":
            mock_iam = MagicMock()
            mock_iam.create_service_specific_credential.return_value = fake_cred_response
            return mock_iam
        return original_client(svc, **kw)

    with (
        patch("aws_bench.utils.bedrock_credentials.boto3.Session", return_value=session),
        patch.object(session, "client", side_effect=_patched_client),
    ):
        token = generate_bearer_token(force=True, no_verify=True)

    assert token == "fresh-key"
