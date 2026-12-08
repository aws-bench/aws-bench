"""Tests for the aws-bench managed tag and the dedicated access role."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from aws_bench.account_management.access_role import (
    ACCESS_ROLE_POLICY_ARN,
    access_role_trust_policy,
    ensure_access_role,
)
from aws_bench.account_management.constants import (
    LEGACY_ORG_ACCESS_ROLE,
    MANAGED_TAG_KEY,
    MANAGED_TAGS,
    ORG_ACCESS_ROLE,
)
from aws_bench.account_management.manager import AccountManager
from aws_bench.account_management.models import OrgInfo
from aws_bench.account_management.organizations import (
    PROTECTED_ACCESS_ROLES,
    OrganizationsClient,
)
from aws_bench.utils.credentials_provider import CredentialProvider

ACCOUNT_ID = "222222222222"
MANAGEMENT_ACCOUNT_ID = "111111111111"


def _client_error(code: str, operation: str = "AssumeRole") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": ""}}, operation)


@pytest.fixture()
def org_client():
    """An OrganizationsClient with a mocked boto3 client."""
    with patch("aws_bench.account_management.organizations.CredentialProvider") as mock_cred_cls:
        mock_cred = MagicMock()
        mock_cred_cls.get.return_value = mock_cred
        mock_boto = MagicMock()
        mock_cred.session.client.return_value = mock_boto
        yield OrganizationsClient(), mock_boto


# ── Tags at creation ──


def test_create_account_names_access_role_and_tags(org_client):
    """CreateAccount carries the managed tag and names the dedicated access role."""
    client, mock_boto = org_client
    mock_boto.create_account.return_value = {"CreateAccountStatus": {"Id": "car-1"}}

    asyncio.run(client._submit_create_account("lambda-x-PRIMARY", "a@example.com"))

    mock_boto.create_account.assert_called_once_with(
        Email="a@example.com",
        AccountName="lambda-x-PRIMARY",
        RoleName=ORG_ACCESS_ROLE,
        Tags=MANAGED_TAGS,
    )


def test_create_ou_tags_the_ou(org_client):
    """CreateOrganizationalUnit carries the managed tag."""
    client, mock_boto = org_client
    mock_boto.create_organizational_unit.return_value = {"OrganizationalUnit": {"Id": "ou-new"}}

    client.create_ou("r-root1", "my-env")

    mock_boto.create_organizational_unit.assert_called_once_with(
        ParentId="r-root1", Name="my-env", Tags=MANAGED_TAGS
    )


def test_both_scp_creates_tag_the_policy(org_client):
    """The role-protection and region-restriction SCPs carry the managed tag."""
    client, mock_boto = org_client
    mock_boto.create_policy.return_value = {"Policy": {"PolicySummary": {"Id": "p-1"}}}

    client._create_org_role_scp("{}")
    client._create_region_restriction_scp("awsbench-region-restrict-x", "{}")

    for create_call in mock_boto.create_policy.call_args_list:
        assert create_call.kwargs["Tags"] == MANAGED_TAGS


def test_no_aws_bench_code_removes_the_managed_tag():
    """Every untag call names a key other than the managed tag key."""
    package = Path(__file__).parents[2] / "aws_bench"
    untag_calls = []
    for path in package.rglob("*.py"):
        untag_calls.extend(re.findall(r"untag_resource\([^)]*\)", path.read_text()))
    assert untag_calls, "expected at least one untag_resource call"
    for untag_call in untag_calls:
        assert "MANAGED_TAG" not in untag_call
        assert MANAGED_TAG_KEY not in untag_call


# ── Role-protection SCP ──


def test_role_protection_scp_guards_and_exempts_both_access_roles():
    """Both access roles are protected, and sessions of either role stay exempt."""
    policy = json.loads(OrganizationsClient._build_role_protection_policy(PROTECTED_ACCESS_ROLES))
    statement = policy["Statement"][0]
    expected = [
        f"arn:aws:iam::*:role/{ORG_ACCESS_ROLE}",
        f"arn:aws:iam::*:role/{LEGACY_ORG_ACCESS_ROLE}",
    ]

    for arn in expected:
        assert arn in statement["Resource"]
    assert statement["Condition"]["ArnNotLike"]["aws:PrincipalArn"] == expected


def test_list_aws_bench_scp_ids_finds_only_aws_bench_policies(org_client):
    """Only the role-protection SCP and region-restriction SCPs count as aws-bench SCPs."""
    client, mock_boto = org_client
    mock_boto.get_paginator.return_value.paginate.return_value = [
        {
            "Policies": [
                {"Name": OrganizationsClient.SCP_NAME, "Id": "p-protect"},
                {"Name": OrganizationsClient.LEGACY_SCP_NAME, "Id": "p-legacy"},
                {"Name": "awsbench-region-restrict-lambda-x", "Id": "p-region"},
                {"Name": "FullAWSAccess", "Id": "p-FullAWSAccess"},
                {"Name": "customer-guardrail", "Id": "p-customer"},
            ]
        }
    ]

    assert client.list_aws_bench_scp_ids() == ["p-protect", "p-legacy", "p-region"]


# ── Access role resolution ──


def test_resolve_access_role_prefers_dedicated_role_and_caches():
    """An account with the dedicated role resolves to it, with one probe per account."""
    mock_session = MagicMock()
    mock_sts = mock_session.client.return_value
    provider = CredentialProvider(session=mock_session)

    assert provider.resolve_access_role(ACCOUNT_ID) == ORG_ACCESS_ROLE
    assert provider.resolve_access_role(ACCOUNT_ID) == ORG_ACCESS_ROLE

    mock_sts.assume_role.assert_called_once()
    assert mock_sts.assume_role.call_args.kwargs["RoleArn"] == (
        f"arn:aws:iam::{ACCOUNT_ID}:role/{ORG_ACCESS_ROLE}"
    )


def test_resolve_access_role_falls_back_to_legacy_role_on_access_denied():
    """An older account without the dedicated role resolves to the legacy role."""
    mock_session = MagicMock()
    mock_session.client.return_value.assume_role.side_effect = _client_error("AccessDenied")
    provider = CredentialProvider(session=mock_session)

    assert provider.resolve_access_role(ACCOUNT_ID) == LEGACY_ORG_ACCESS_ROLE


def test_resolve_access_role_raises_other_errors():
    """A throttle or other STS error is not read as a missing role."""
    mock_session = MagicMock()
    mock_session.client.return_value.assume_role.side_effect = _client_error("Throttling")
    provider = CredentialProvider(session=mock_session)

    with pytest.raises(ClientError):
        provider.resolve_access_role(ACCOUNT_ID)


def test_get_session_for_account_assumes_resolved_access_role():
    """ORG_ACCESS_ROLE requests go to the role the account actually has."""
    provider = CredentialProvider(session=MagicMock())
    provider.remember_access_role(ACCOUNT_ID, LEGACY_ORG_ACCESS_ROLE)

    with patch(
        "aws_bench.utils.credentials_provider._create_refreshable_session"
    ) as create_session:
        provider.get_session_for_account(ACCOUNT_ID, ORG_ACCESS_ROLE, "app-session")

    assert create_session.call_args.args[1] == (
        f"arn:aws:iam::{ACCOUNT_ID}:role/{LEGACY_ORG_ACCESS_ROLE}"
    )


# ── ensure_access_role ──


def _provider_for(resolved_role: str) -> MagicMock:
    provider = MagicMock(spec=CredentialProvider)
    provider.resolve_access_role.return_value = resolved_role
    provider.get_caller_account_id.return_value = MANAGEMENT_ACCOUNT_ID
    return provider


def test_ensure_access_role_skips_account_that_has_it():
    """No IAM call happens when the account already has the dedicated role."""
    provider = _provider_for(ORG_ACCESS_ROLE)

    assert ensure_access_role(provider, ACCOUNT_ID) is False

    provider.get_session_for_account.assert_not_called()


def test_ensure_access_role_creates_role_through_legacy_role():
    """An older account gets the dedicated role, with the Organizations trust and policy."""
    provider = _provider_for(LEGACY_ORG_ACCESS_ROLE)
    iam = provider.get_session_for_account.return_value.client.return_value

    assert ensure_access_role(provider, ACCOUNT_ID) is True

    assert provider.get_session_for_account.call_args.args[1] == LEGACY_ORG_ACCESS_ROLE
    iam.create_role.assert_called_once_with(
        RoleName=ORG_ACCESS_ROLE,
        AssumeRolePolicyDocument=access_role_trust_policy(MANAGEMENT_ACCOUNT_ID),
    )
    iam.attach_role_policy.assert_called_once_with(
        RoleName=ORG_ACCESS_ROLE, PolicyArn=ACCESS_ROLE_POLICY_ARN
    )
    provider.wait_for_role.assert_called_once_with(ACCOUNT_ID, ORG_ACCESS_ROLE)
    provider.remember_access_role.assert_called_once_with(ACCOUNT_ID, ORG_ACCESS_ROLE)


def test_ensure_access_role_tolerates_a_role_created_by_an_earlier_run():
    """A role left by an interrupted run still gets its policy and counts as present."""
    provider = _provider_for(LEGACY_ORG_ACCESS_ROLE)
    iam = provider.get_session_for_account.return_value.client.return_value
    iam.create_role.side_effect = _client_error("EntityAlreadyExists", "CreateRole")

    assert ensure_access_role(provider, ACCOUNT_ID) is False

    iam.attach_role_policy.assert_called_once()
    provider.remember_access_role.assert_called_once_with(ACCOUNT_ID, ORG_ACCESS_ROLE)


def test_access_role_trusts_the_management_account():
    """The trust policy matches the one Organizations gives a new account's role."""
    trust = json.loads(access_role_trust_policy(MANAGEMENT_ACCOUNT_ID))
    assert trust["Statement"] == [
        {
            "Effect": "Allow",
            "Principal": {"AWS": f"arn:aws:iam::{MANAGEMENT_ACCOUNT_ID}:root"},
            "Action": "sts:AssumeRole",
        }
    ]


# ── env backfill-access ──


@pytest.fixture()
def manager():
    """An AccountManager with a mocked OrganizationsClient."""
    with patch("aws_bench.account_management.manager.OrganizationsClient") as mock_org_cls:
        mock_org = MagicMock()
        mock_org_cls.return_value = mock_org
        mock_org.get_org_info.return_value = OrgInfo(
            org_id="o-abc",
            root_id="r-root1",
            management_account_id=MANAGEMENT_ACCOUNT_ID,
            management_account_email="mgmt@example.com",
        )
        mock_org.find_ou_by_name.return_value = "ou-env"
        yield AccountManager(), mock_org


def test_backfill_access_tags_and_prepares_active_accounts(manager):
    """The OU, active accounts and aws-bench SCPs get the tag, and accounts get the role."""
    mgr, mock_org = manager
    mock_org.list_accounts_in_ou.return_value = [
        {"Id": "222222222222", "Status": "ACTIVE"},
        {"Id": "333333333333", "Status": "ACTIVE"},
        {"Id": "444444444444", "Status": "SUSPENDED"},
    ]
    mock_org.list_aws_bench_scp_ids.return_value = ["p-protect", "p-region"]

    with patch(
        "aws_bench.account_management.access_role.ensure_access_role",
        side_effect=[True, False],
    ) as ensure:
        results = mgr.backfill_access("my-env")

    assert results == {
        "222222222222": "ROLE CREATED",
        "333333333333": "ROLE PRESENT",
        "444444444444": "SKIPPED (SUSPENDED)",
    }
    tagged = [c.args[0] for c in mock_org.tag_managed.call_args_list]
    assert tagged == ["ou-env", "222222222222", "333333333333", "p-protect", "p-region"]
    assert [c.args[1] for c in ensure.call_args_list] == ["222222222222", "333333333333"]
    mock_org.ensure_org_role_protection_scp.assert_called_once_with("ou-env")


def test_backfill_access_is_disabled_in_preexisting_mode(manager):
    """Pre-existing account mode refuses the command before any Organizations call."""
    mgr, mock_org = manager
    mgr._preexisting = MagicMock()

    with pytest.raises(RuntimeError, match="pre-existing account mode"):
        mgr.backfill_access("my-env")

    mock_org.get_org_info.assert_not_called()


# ── fast-scan Lambda ──


def test_fastscan_lambda_falls_back_to_legacy_role():
    """The scan Lambda reaches an older account through the legacy role."""
    from aws_bench.resource_management.fastscan import lambda_handler

    creds = {"Credentials": {"AccessKeyId": "AK", "SecretAccessKey": "SK", "SessionToken": "ST"}}
    with patch.object(lambda_handler.boto3, "client") as client:
        client.return_value.assume_role.side_effect = [_client_error("AccessDenied"), creds]
        lambda_handler._session_for_account(ACCOUNT_ID, "us-east-1")

    role_arns = [c.kwargs["RoleArn"] for c in client.return_value.assume_role.call_args_list]
    assert role_arns == [
        f"arn:aws:iam::{ACCOUNT_ID}:role/{ORG_ACCESS_ROLE}",
        f"arn:aws:iam::{ACCOUNT_ID}:role/{LEGACY_ORG_ACCESS_ROLE}",
    ]


# ── Legacy role-protection SCP ──


def _scp_org_client(org_client, policies, attached):
    """Set up the mocks of ensure_org_role_protection_scp: listed SCPs and their targets."""
    client, mock_boto = org_client
    mock_boto.get_paginator.return_value.paginate.return_value = [{"Policies": policies}]
    mock_boto.enable_policy_type.side_effect = _client_error(
        "PolicyTypeAlreadyEnabledException", "EnablePolicyType"
    )
    mock_boto.describe_organization.return_value = {
        "Organization": {
            "Id": "o-abc",
            "MasterAccountId": MANAGEMENT_ACCOUNT_ID,
            "MasterAccountEmail": "mgmt@example.com",
        }
    }
    mock_boto.list_roots.return_value = {
        "Roots": [
            {
                "Id": "r-root1",
                "PolicyTypes": [{"Type": "SERVICE_CONTROL_POLICY", "Status": "ENABLED"}],
            }
        ]
    }
    desired = OrganizationsClient._build_role_protection_policy(PROTECTED_ACCESS_ROLES)
    mock_boto.describe_policy.return_value = {"Policy": {"Content": desired}}
    mock_boto.list_targets_for_policy.side_effect = lambda PolicyId: {
        "Targets": [{"TargetId": "ou-env"}] if PolicyId in attached else []
    }
    return client, mock_boto


def test_role_protection_detaches_legacy_scp_after_attaching_current(org_client):
    """The OU gets the current SCP first, then loses the legacy SCP, whose content stays."""
    client, mock_boto = _scp_org_client(
        org_client,
        [
            {"Name": OrganizationsClient.SCP_NAME, "Id": "p-current"},
            {"Name": OrganizationsClient.LEGACY_SCP_NAME, "Id": "p-legacy"},
        ],
        attached={"p-legacy"},
    )

    client.ensure_org_role_protection_scp("ou-env")

    calls = [c[0] for c in mock_boto.method_calls if c[0] in ("attach_policy", "detach_policy")]
    assert calls == ["attach_policy", "detach_policy"]
    mock_boto.attach_policy.assert_called_once_with(PolicyId="p-current", TargetId="ou-env")
    mock_boto.detach_policy.assert_called_once_with(PolicyId="p-legacy", TargetId="ou-env")
    mock_boto.update_policy.assert_not_called()


def test_role_protection_leaves_legacy_scp_on_other_ous(org_client):
    """The legacy SCP stays where this OU does not have it, so other environments keep it."""
    client, mock_boto = _scp_org_client(
        org_client,
        [
            {"Name": OrganizationsClient.SCP_NAME, "Id": "p-current"},
            {"Name": OrganizationsClient.LEGACY_SCP_NAME, "Id": "p-legacy"},
        ],
        attached={"p-current"},
    )

    client.ensure_org_role_protection_scp("ou-env")

    mock_boto.attach_policy.assert_not_called()
    mock_boto.detach_policy.assert_not_called()
    mock_boto.update_policy.assert_not_called()


def test_policy_attachment_check_reads_every_page_of_targets(org_client):
    """A target on the second page of ListTargetsForPolicy counts as attached."""
    client, mock_boto = org_client
    mock_boto.list_targets_for_policy.side_effect = [
        {"Targets": [{"TargetId": f"ou-other-{i}"} for i in range(20)], "NextToken": "t-2"},
        {"Targets": [{"TargetId": "ou-env"}]},
    ]

    assert client._is_policy_attached("p-legacy", "ou-env") is True
    assert mock_boto.list_targets_for_policy.call_args_list[1].kwargs == {
        "PolicyId": "p-legacy",
        "NextToken": "t-2",
    }


def test_fastscan_lambda_names_differ_from_older_versions():
    """An older version's redeploy of its Lambda leaves this version's Lambda and role alone."""
    from aws_bench.resource_management.fastscan import constants

    assert constants.LAMBDA_FUNCTION_NAME != "awsbench-fastscan-discovery"
    assert constants.LAMBDA_ROLE_NAME != "awsbench-fastscan-discovery-role"
