"""Tests for aws_bench.account_management.organizations."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock, call, patch

import pytest
from botocore.exceptions import ClientError
from tenacity import stop_after_attempt, wait_none

from aws_bench.account_management.exceptions import (
    AccountCreationError,
    NotManagementAccountError,
    OrganizationNotReadyError,
)
from aws_bench.account_management.models import OrgInfo
from aws_bench.account_management.organizations import OrganizationsClient


@pytest.fixture()
def org_client():
    """Create an OrganizationsClient with mocked boto3 and credentials."""
    with patch("aws_bench.account_management.organizations.CredentialProvider") as mock_cred_cls:
        mock_cred = MagicMock()
        mock_cred_cls.get.return_value = mock_cred
        mock_boto = MagicMock()
        mock_cred.session.client.return_value = mock_boto
        mock_cred.get_caller_account_id.return_value = "111111111111"

        client = OrganizationsClient()
        yield client, mock_boto


# ── get_org_info ──


def test_get_org_info_returns_org_info(org_client):
    """Returns OrgInfo with correct fields from the API response."""
    client, mock_boto = org_client
    mock_boto.describe_organization.return_value = {
        "Organization": {
            "Id": "o-abc",
            "MasterAccountId": "111111111111",
            "MasterAccountEmail": "mgmt@example.com",
        }
    }
    mock_boto.list_roots.return_value = {"Roots": [{"Id": "r-root1"}]}

    info = client.get_org_info()
    assert isinstance(info, OrgInfo)
    assert info.org_id == "o-abc"
    assert info.root_id == "r-root1"


def test_get_org_info_raises_when_no_roots(org_client):
    """Raises OrganizationNotReadyError when no roots exist."""
    client, mock_boto = org_client
    mock_boto.describe_organization.return_value = {
        "Organization": {"Id": "o-abc", "MasterAccountId": "111", "MasterAccountEmail": "m@e"}
    }
    mock_boto.list_roots.return_value = {"Roots": []}

    with pytest.raises(OrganizationNotReadyError):
        client.get_org_info()


# ── create_organization ──


def test_create_organization_successfully(org_client):
    """Creates organization with ALL features."""
    client, mock_boto = org_client
    mock_boto.create_organization.return_value = {}
    client.create_organization()
    mock_boto.create_organization.assert_called_once_with(FeatureSet="ALL")


def test_create_organization_idempotent_when_already_exists(org_client):
    """Does not raise when organization already exists and caller is management account."""
    client, mock_boto = org_client
    error_response = {"Error": {"Code": "AlreadyInOrganizationException", "Message": ""}}
    mock_boto.create_organization.side_effect = ClientError(error_response, "CreateOrganization")
    mock_boto.describe_organization.return_value = {
        "Organization": {"Id": "o-abc", "MasterAccountId": "111111111111"}
    }

    client.create_organization()  # should not raise


def test_create_organization_raises_not_management_account(org_client):
    """Raises NotManagementAccountError when caller is not the management account."""
    client, mock_boto = org_client
    error_response = {"Error": {"Code": "AlreadyInOrganizationException", "Message": ""}}
    mock_boto.create_organization.side_effect = ClientError(error_response, "CreateOrganization")
    mock_boto.describe_organization.return_value = {
        "Organization": {"Id": "o-abc", "MasterAccountId": "999999999999"}
    }

    with pytest.raises(NotManagementAccountError):
        client.create_organization()


def test_create_organization_reraises_unexpected_client_error(org_client):
    """Re-raises unexpected ClientErrors."""
    client, mock_boto = org_client
    error_response = {"Error": {"Code": "ServiceException", "Message": "boom"}}
    mock_boto.create_organization.side_effect = ClientError(error_response, "CreateOrganization")

    with pytest.raises(ClientError):
        client.create_organization()


# ── find_ou_by_name ──


def test_find_ou_by_name_finds_existing(org_client):
    """Returns OU ID when a matching OU exists."""
    client, mock_boto = org_client
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {"OrganizationalUnits": [{"Id": "ou-123", "Name": "test-env"}]}
    ]
    mock_boto.get_paginator.return_value = paginator

    assert client.find_ou_by_name("r-root1", "test-env") == "ou-123"


def test_find_ou_by_name_returns_none_when_not_found(org_client):
    """Returns None when no matching OU exists."""
    client, mock_boto = org_client
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {"OrganizationalUnits": [{"Id": "ou-123", "Name": "other-env"}]}
    ]
    mock_boto.get_paginator.return_value = paginator

    assert client.find_ou_by_name("r-root1", "test-env") is None


# ── create_ou ──


def test_create_ou_returns_ou_id(org_client):
    """Creates an OU and returns its ID."""
    client, mock_boto = org_client
    mock_boto.create_organizational_unit.return_value = {"OrganizationalUnit": {"Id": "ou-new"}}

    assert client.create_ou("r-root1", "my-env") == "ou-new"
    mock_boto.create_organizational_unit.assert_called_once_with(ParentId="r-root1", Name="my-env")


# ── list_accounts_in_ou ──


def test_list_accounts_in_ou_returns_across_pages(org_client):
    """Aggregates accounts from multiple paginated responses."""
    client, mock_boto = org_client
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {"Accounts": [{"Id": "111", "Status": "ACTIVE"}]},
        {"Accounts": [{"Id": "222", "Status": "ACTIVE"}]},
    ]
    mock_boto.get_paginator.return_value = paginator

    assert len(client.list_accounts_in_ou("ou-123")) == 2


# ── get_tags ──


def test_get_tags_returns_dict(org_client):
    """Returns tags as a key-value dict."""
    client, mock_boto = org_client
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {"Tags": [{"Key": "Env", "Value": "test"}, {"Key": "Team", "Value": "bench"}]}
    ]
    mock_boto.get_paginator.return_value = paginator

    assert client.get_tags("acct-123") == {"Env": "test", "Team": "bench"}


def test_get_tags_returns_across_pages(org_client):
    """Aggregates tags from multiple paginated responses."""
    client, mock_boto = org_client
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {"Tags": [{"Key": "Env", "Value": "test"}]},
        {"Tags": [{"Key": "Team", "Value": "bench"}]},
    ]
    mock_boto.get_paginator.return_value = paginator

    assert client.get_tags("acct-123") == {"Env": "test", "Team": "bench"}


# ── create_account (async) ──


def test_create_account_successfully(org_client):
    """Creates an account and returns the account ID on success."""
    client, mock_boto = org_client
    mock_boto.create_account.return_value = {"CreateAccountStatus": {"Id": "req-1"}}
    mock_boto.describe_create_account_status.return_value = {
        "CreateAccountStatus": {"State": "SUCCEEDED", "AccountId": "222222222222"}
    }

    assert asyncio.run(client.create_account("agent", "agent@example.com")) == "222222222222"


def test_create_account_raises_on_failure(org_client):
    """Raises AccountCreationError when account creation fails."""
    client, mock_boto = org_client
    mock_boto.create_account.return_value = {"CreateAccountStatus": {"Id": "req-1"}}
    mock_boto.describe_create_account_status.return_value = {
        "CreateAccountStatus": {"State": "FAILED", "FailureReason": "EMAIL_ALREADY_EXISTS"}
    }

    with pytest.raises(AccountCreationError, match="EMAIL_ALREADY_EXISTS"):
        asyncio.run(client.create_account("agent", "agent@example.com"))


def test_create_account_retries_submission_on_concurrent_modification(org_client, monkeypatch):
    """Retries only the CreateAccount submission on ConcurrentModificationException."""
    client, mock_boto = org_client
    conflict = ClientError(
        {"Error": {"Code": "ConcurrentModificationException", "Message": "busy"}},
        "CreateAccount",
    )
    mock_boto.create_account.side_effect = [
        conflict,
        {"CreateAccountStatus": {"Id": "req-2"}},
    ]
    mock_boto.describe_create_account_status.return_value = {
        "CreateAccountStatus": {"State": "SUCCEEDED", "AccountId": "222222222222"}
    }
    monkeypatch.setattr(client._submit_create_account.retry, "wait", wait_none())

    assert asyncio.run(client.create_account("agent", "agent@example.com")) == "222222222222"

    assert mock_boto.create_account.call_count == 2
    mock_boto.describe_create_account_status.assert_called_once_with(CreateAccountRequestId="req-2")


def test_create_account_does_not_resubmit_when_polling_has_conflict(org_client):
    """Polling-side ClientErrors must not re-enter the CreateAccount submission."""
    client, mock_boto = org_client
    mock_boto.create_account.return_value = {"CreateAccountStatus": {"Id": "req-1"}}
    mock_boto.describe_create_account_status.side_effect = ClientError(
        {"Error": {"Code": "ConcurrentModificationException", "Message": "busy"}},
        "DescribeCreateAccountStatus",
    )

    with pytest.raises(ClientError):
        asyncio.run(client.create_account("agent", "agent@example.com"))

    assert mock_boto.create_account.call_count == 1
    mock_boto.describe_create_account_status.assert_called_once_with(CreateAccountRequestId="req-1")


# ── move_account_to_ou (async) ──


def test_move_account_to_ou_moves_account(org_client):
    """Moves account from current parent to target OU."""
    client, mock_boto = org_client
    mock_boto.list_parents.return_value = {"Parents": [{"Id": "r-root1"}]}

    asyncio.run(client.move_account_to_ou("222", "ou-target"))

    mock_boto.move_account.assert_called_once_with(
        AccountId="222", SourceParentId="r-root1", DestinationParentId="ou-target"
    )


def test_move_account_to_ou_skips_when_already_in_ou(org_client):
    """Skips move when account is already in the target OU."""
    client, mock_boto = org_client
    mock_boto.list_parents.return_value = {"Parents": [{"Id": "ou-target"}]}

    asyncio.run(client.move_account_to_ou("222", "ou-target"))

    mock_boto.move_account.assert_not_called()


def test_move_account_to_ou_retries_on_concurrent_modification(org_client, monkeypatch):
    """Retries MoveAccount when AWS Organizations raises ConcurrentModificationException."""
    client, mock_boto = org_client
    mock_boto.list_parents.return_value = {"Parents": [{"Id": "r-root1"}]}
    conflict = ClientError(
        {"Error": {"Code": "ConcurrentModificationException", "Message": "busy"}},
        "MoveAccount",
    )
    mock_boto.move_account.side_effect = [conflict, None]

    monkeypatch.setattr(client.move_account_to_ou.retry, "wait", wait_none())
    asyncio.run(client.move_account_to_ou("222", "ou-target"))

    assert mock_boto.move_account.call_count == 2


# ── tag_resource (async) ──


def test_tag_resource_tags_resource(org_client):
    """Tags a resource with the given key-value pair."""
    client, mock_boto = org_client
    asyncio.run(client.tag_resource("222", "Env", "test"))

    mock_boto.tag_resource.assert_called_once_with(
        ResourceId="222", Tags=[{"Key": "Env", "Value": "test"}]
    )


# ── SCP Protection Tests ──


def test_ensure_scp_creates_and_attaches(org_client):
    """Creates SCP and attaches to OU when neither exists."""
    client, mock_boto = org_client
    mock_boto.get_paginator.return_value.paginate.return_value = [{"Policies": []}]
    mock_boto.create_policy.return_value = {"Policy": {"PolicySummary": {"Id": "p-new123"}}}
    mock_boto.list_targets_for_policy.return_value = {"Targets": []}
    mock_boto.enable_policy_type.return_value = {}
    mock_boto.describe_organization.return_value = {
        "Organization": {
            "Id": "o-abc",
            "MasterAccountId": "111111111111",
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

    client.ensure_org_role_protection_scp("ou-test")

    mock_boto.create_policy.assert_called_once()
    mock_boto.attach_policy.assert_called_once_with(PolicyId="p-new123", TargetId="ou-test")


def test_ensure_scp_reuses_existing_policy(org_client):
    """Reuses existing SCP by name, reconciles content, and attaches to OU."""
    from aws_bench.account_management.organizations import OrganizationsClient

    client, mock_boto = org_client
    mock_boto.get_paginator.return_value.paginate.return_value = [
        {"Policies": [{"Name": "awsbench-protect-org-access-role", "Id": "p-exist"}]}
    ]
    # Return current content matching the desired state (no update needed)
    desired = OrganizationsClient._build_role_protection_policy("OrganizationAccountAccessRole")
    mock_boto.describe_policy.return_value = {"Policy": {"Content": desired}}
    mock_boto.list_targets_for_policy.return_value = {"Targets": []}
    mock_boto.enable_policy_type.side_effect = ClientError(
        {"Error": {"Code": "PolicyTypeAlreadyEnabledException", "Message": ""}}, "EnablePolicyType"
    )
    mock_boto.describe_organization.return_value = {
        "Organization": {
            "Id": "o-abc",
            "MasterAccountId": "111111111111",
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

    client.ensure_org_role_protection_scp("ou-test")

    mock_boto.create_policy.assert_not_called()
    mock_boto.update_policy.assert_not_called()
    mock_boto.attach_policy.assert_called_once_with(PolicyId="p-exist", TargetId="ou-test")


def test_ensure_scp_skips_when_already_attached(org_client):
    """No-op when SCP already attached to the OU."""
    from aws_bench.account_management.organizations import OrganizationsClient

    client, mock_boto = org_client
    mock_boto.get_paginator.return_value.paginate.return_value = [
        {"Policies": [{"Name": "awsbench-protect-org-access-role", "Id": "p-exist"}]}
    ]
    desired = OrganizationsClient._build_role_protection_policy("OrganizationAccountAccessRole")
    mock_boto.describe_policy.return_value = {"Policy": {"Content": desired}}
    mock_boto.list_targets_for_policy.return_value = {
        "Targets": [{"TargetId": "ou-test", "Type": "ORGANIZATIONAL_UNIT"}]
    }
    mock_boto.enable_policy_type.side_effect = ClientError(
        {"Error": {"Code": "PolicyTypeAlreadyEnabledException", "Message": ""}}, "EnablePolicyType"
    )
    mock_boto.describe_organization.return_value = {
        "Organization": {
            "Id": "o-abc",
            "MasterAccountId": "111111111111",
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

    client.ensure_org_role_protection_scp("ou-test")

    mock_boto.create_policy.assert_not_called()
    mock_boto.attach_policy.assert_not_called()


def test_ensure_scp_retries_on_policy_type_not_enabled(org_client):
    """Retries attach_policy when PolicyTypeNotEnabledException indicates propagation delay."""
    from aws_bench.account_management.organizations import OrganizationsClient

    client, mock_boto = org_client
    mock_boto.get_paginator.return_value.paginate.return_value = [
        {"Policies": [{"Name": "awsbench-protect-org-access-role", "Id": "p-exist"}]}
    ]
    desired = OrganizationsClient._build_role_protection_policy("OrganizationAccountAccessRole")
    mock_boto.describe_policy.return_value = {"Policy": {"Content": desired}}
    mock_boto.list_targets_for_policy.return_value = {"Targets": []}
    mock_boto.enable_policy_type.side_effect = ClientError(
        {"Error": {"Code": "PolicyTypeAlreadyEnabledException", "Message": ""}}, "EnablePolicyType"
    )
    mock_boto.describe_organization.return_value = {
        "Organization": {
            "Id": "o-abc",
            "MasterAccountId": "111111111111",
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

    not_enabled_err = ClientError(
        {"Error": {"Code": "PolicyTypeNotEnabledException", "Message": "Not enabled yet"}},
        "AttachPolicy",
    )
    mock_boto.attach_policy.side_effect = [not_enabled_err, not_enabled_err, None]

    client.ensure_org_role_protection_scp("ou-test")

    assert mock_boto.attach_policy.call_count == 3


# The actions that delete a framework role or change its permissions, trust or permissions
# boundary. An exact match, so removing an action from the deny fails the test.
_EXPECTED_ROLE_WRITE_ACTIONS = {
    "iam:DeleteRole",
    "iam:UpdateRole",
    "iam:DeleteRolePolicy",
    "iam:PutRolePolicy",
    "iam:AttachRolePolicy",
    "iam:DetachRolePolicy",
    "iam:UpdateAssumeRolePolicy",
    "iam:PutRolePermissionsBoundary",
    "iam:DeleteRolePermissionsBoundary",
    "iam:PassRole",
}


def _protect_statement() -> dict:
    doc = json.loads(
        OrganizationsClient._build_role_protection_policy("OrganizationAccountAccessRole")
    )
    (stmt,) = [s for s in doc["Statement"] if s["Sid"] == "ProtectFrameworkRoles"]
    return stmt


def test_role_protection_scp_denies_every_role_write_action():
    """The deny lists exactly the expected actions, including both boundary actions."""
    stmt = _protect_statement()

    assert stmt["Effect"] == "Deny"
    assert set(stmt["Action"]) == _EXPECTED_ROLE_WRITE_ACTIONS


def test_role_protection_scp_keeps_resources_and_org_access_exemption():
    """Both framework roles stay protected and only the org-access role is exempt."""
    stmt = _protect_statement()

    assert stmt["Resource"] == [
        "arn:aws:iam::*:role/OrganizationAccountAccessRole",
        "arn:aws:iam::*:role/cfn-service-execution",
    ]
    assert stmt["Condition"] == {
        "ArnNotLike": {"aws:PrincipalArn": "arn:aws:iam::*:role/OrganizationAccountAccessRole"}
    }


def _toolkit_statement() -> dict:
    doc = json.loads(
        OrganizationsClient._build_role_protection_policy("OrganizationAccountAccessRole")
    )
    (stmt,) = [s for s in doc["Statement"] if s["Sid"] == "ProtectDeployToolkit"]
    return stmt


def test_role_protection_scp_protects_the_cdk_bootstrap():
    """The bootstrap's roles, assets bucket and image repository are denied to agents."""
    stmt = _toolkit_statement()

    assert stmt["Effect"] == "Deny"
    assert stmt["Resource"] == [
        "arn:aws:iam::*:role/cdk-platform-*",
        "arn:aws:s3:::cdk-platform-assets-*",
        "arn:aws:ecr:*:*:repository/cdk-platform-container-assets-*",
    ]
    actions = set(stmt["Action"])
    assert actions >= _EXPECTED_ROLE_WRITE_ACTIONS
    # CreateRole and AssumeRole are what stop an agent from becoming an exempt bootstrap role.
    assert {"iam:CreateRole", "sts:AssumeRole", "s3:Put*", "s3:Delete*", "ecr:Put*"} <= actions
    # Reads stay allowed: the resource scanner lists and describes these resources.
    assert not any(a.startswith(("s3:Get", "s3:List", "ecr:Describe")) for a in actions)
    # Organizations accepts a wildcard only at the end of an SCP action.
    assert all("*" not in a[:-1] for a in actions)


def test_role_protection_scp_exempts_only_framework_principals_on_the_bootstrap():
    """The CloudFormation execution role is not exempt: an agent can act through it."""
    exempt = _toolkit_statement()["Condition"]["ArnNotLike"]["aws:PrincipalArn"]

    assert exempt == [
        "arn:aws:iam::*:role/OrganizationAccountAccessRole",
        "arn:aws:iam::*:role/cfn-service-execution",
        "arn:aws:iam::*:role/cdk-platform-deploy-role-*",
        "arn:aws:iam::*:role/cdk-platform-file-publishing-role-*",
        "arn:aws:iam::*:role/cdk-platform-image-publishing-role-*",
    ]
    assert not any("cfn-exec" in arn or arn.endswith("cdk-platform-*") for arn in exempt)


def test_role_protection_scp_reveals_nothing_and_fits_the_size_limit():
    """No benchmark wording in the document, and it stays under the 5120-character SCP limit."""
    content = OrganizationsClient._build_role_protection_policy("OrganizationAccountAccessRole")

    assert "bench" not in content.lower()
    assert len(content) < 5120


def test_ensure_scp_updates_policy_missing_boundary_actions(org_client):
    """An SCP created before the boundary actions were added is updated in place on init."""
    client, mock_boto = org_client
    mock_boto.get_paginator.return_value.paginate.return_value = [
        {"Policies": [{"Name": "awsbench-protect-org-access-role", "Id": "p-exist"}]}
    ]
    old_doc = json.loads(
        OrganizationsClient._build_role_protection_policy("OrganizationAccountAccessRole")
    )
    old_doc["Statement"][0]["Action"] = [
        "iam:DeleteRole",
        "iam:UpdateRole",
        "iam:DeleteRolePolicy",
        "iam:PutRolePolicy",
        "iam:AttachRolePolicy",
        "iam:DetachRolePolicy",
        "iam:UpdateAssumeRolePolicy",
    ]
    mock_boto.describe_policy.return_value = {"Policy": {"Content": json.dumps(old_doc)}}
    mock_boto.list_targets_for_policy.return_value = {
        "Targets": [{"TargetId": "ou-test", "Type": "ORGANIZATIONAL_UNIT"}]
    }
    mock_boto.enable_policy_type.side_effect = ClientError(
        {"Error": {"Code": "PolicyTypeAlreadyEnabledException", "Message": ""}}, "EnablePolicyType"
    )
    mock_boto.describe_organization.return_value = {
        "Organization": {
            "Id": "o-abc",
            "MasterAccountId": "111111111111",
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

    client.ensure_org_role_protection_scp("ou-test")

    mock_boto.update_policy.assert_called_once()
    kwargs = mock_boto.update_policy.call_args.kwargs
    assert kwargs["PolicyId"] == "p-exist"
    assert json.loads(kwargs["Content"]) == json.loads(
        OrganizationsClient._build_role_protection_policy("OrganizationAccountAccessRole")
    )


# ── Region Restriction SCP Tests ──


def test_ensure_region_restriction_scp_creates_and_attaches_to_accounts(org_client):
    client, mock_boto = org_client
    mock_boto.get_paginator.return_value.paginate.return_value = [{"Policies": []}]
    mock_boto.create_policy.return_value = {"Policy": {"PolicySummary": {"Id": "p-reg123"}}}
    mock_boto.list_targets_for_policy.return_value = {"Targets": []}
    mock_boto.enable_policy_type.return_value = {}
    mock_boto.describe_organization.return_value = {
        "Organization": {
            "Id": "o-abc",
            "MasterAccountId": "111111111111",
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

    client.ensure_region_restriction_scp("my-scenario", ["us-east-1"], ["111", "222"])

    mock_boto.create_policy.assert_called_once()
    call_args = mock_boto.create_policy.call_args
    assert call_args.kwargs["Name"] == "awsbench-region-restrict-my-scenario"
    assert mock_boto.attach_policy.call_count == 2
    mock_boto.attach_policy.assert_any_call(PolicyId="p-reg123", TargetId="111")
    mock_boto.attach_policy.assert_any_call(PolicyId="p-reg123", TargetId="222")


def _stub_region_scp_prereqs(mock_boto: MagicMock) -> None:
    """SCPs enabled on the root; no existing policy (created as p-reg123); nothing attached."""
    mock_boto.get_paginator.return_value.paginate.return_value = [{"Policies": []}]
    mock_boto.create_policy.return_value = {"Policy": {"PolicySummary": {"Id": "p-reg123"}}}
    mock_boto.list_targets_for_policy.return_value = {"Targets": []}
    mock_boto.enable_policy_type.return_value = {}
    mock_boto.describe_organization.return_value = {
        "Organization": {
            "Id": "o-abc",
            "MasterAccountId": "111111111111",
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


def test_ensure_region_restriction_scp_retries_attach_on_concurrent_modification(
    org_client, monkeypatch
):
    """A parallel attach in the same org (CME) is retried instead of failing the account."""
    client, mock_boto = org_client
    _stub_region_scp_prereqs(mock_boto)
    conflict = ClientError(
        {"Error": {"Code": "ConcurrentModificationException", "Message": "busy"}},
        "AttachPolicy",
    )
    mock_boto.attach_policy.side_effect = [conflict, None]
    monkeypatch.setattr(client._attach_policy_with_retry.retry, "wait", wait_none())

    client.ensure_region_restriction_scp("my-scenario", ["us-east-1"], ["111"])

    assert mock_boto.attach_policy.call_args_list == [
        call(PolicyId="p-reg123", TargetId="111"),
        call(PolicyId="p-reg123", TargetId="111"),
    ]
    # Retried at the attach call, not by re-running the whole reconciliation.
    mock_boto.enable_policy_type.assert_called_once()
    mock_boto.create_policy.assert_called_once()


def test_ensure_region_restriction_scp_surfaces_persistent_concurrent_modification(
    org_client, monkeypatch
):
    """A CME that never clears surfaces as the original ClientError once retries run out."""
    client, mock_boto = org_client
    _stub_region_scp_prereqs(mock_boto)
    mock_boto.attach_policy.side_effect = ClientError(
        {"Error": {"Code": "ConcurrentModificationException", "Message": "busy"}},
        "AttachPolicy",
    )
    monkeypatch.setattr(client._attach_policy_with_retry.retry, "wait", wait_none())
    monkeypatch.setattr(client._attach_policy_with_retry.retry, "stop", stop_after_attempt(3))

    with pytest.raises(ClientError, match="ConcurrentModificationException"):
        client.ensure_region_restriction_scp("my-scenario", ["us-east-1"], ["111"])

    assert mock_boto.attach_policy.call_count == 3


def test_ensure_region_restriction_scp_does_not_retry_other_attach_errors(org_client, monkeypatch):
    """Non-transient AttachPolicy errors still fail on the first attempt."""
    client, mock_boto = org_client
    _stub_region_scp_prereqs(mock_boto)
    mock_boto.attach_policy.side_effect = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "denied"}},
        "AttachPolicy",
    )
    # Bound the loop so an over-broad retry predicate fails fast instead of spinning for 60s.
    monkeypatch.setattr(client._attach_policy_with_retry.retry, "wait", wait_none())
    monkeypatch.setattr(client._attach_policy_with_retry.retry, "stop", stop_after_attempt(3))

    with pytest.raises(ClientError, match="AccessDeniedException"):
        client.ensure_region_restriction_scp("my-scenario", ["us-east-1"], ["111"])

    assert mock_boto.attach_policy.call_count == 1


def test_ensure_region_restriction_scp_reuses_existing_policy(org_client):
    """Reuses existing per-scenario SCP and attaches to accounts."""
    client, mock_boto = org_client
    mock_boto.get_paginator.return_value.paginate.return_value = [
        {"Policies": [{"Name": "awsbench-region-restrict-my-scenario", "Id": "p-exist"}]}
    ]
    mock_boto.list_targets_for_policy.return_value = {"Targets": []}
    mock_boto.describe_policy.return_value = {
        "Policy": {"Content": client._build_region_restriction_policy(["us-east-1"])}
    }
    mock_boto.enable_policy_type.side_effect = ClientError(
        {"Error": {"Code": "PolicyTypeAlreadyEnabledException", "Message": ""}}, "EnablePolicyType"
    )
    mock_boto.describe_organization.return_value = {
        "Organization": {
            "Id": "o-abc",
            "MasterAccountId": "111111111111",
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

    client.ensure_region_restriction_scp("my-scenario", ["us-east-1"], ["333"])

    mock_boto.create_policy.assert_not_called()
    mock_boto.attach_policy.assert_called_once_with(PolicyId="p-exist", TargetId="333")


def test_ensure_region_restriction_scp_skips_already_attached_accounts(org_client):
    """Skips accounts that already have the SCP attached."""
    client, mock_boto = org_client
    mock_boto.get_paginator.return_value.paginate.return_value = [
        {"Policies": [{"Name": "awsbench-region-restrict-my-scenario", "Id": "p-exist"}]}
    ]
    mock_boto.list_targets_for_policy.return_value = {
        "Targets": [{"TargetId": "111", "Type": "ACCOUNT"}]
    }
    mock_boto.describe_policy.return_value = {
        "Policy": {"Content": client._build_region_restriction_policy(["us-east-1"])}
    }
    mock_boto.enable_policy_type.side_effect = ClientError(
        {"Error": {"Code": "PolicyTypeAlreadyEnabledException", "Message": ""}}, "EnablePolicyType"
    )
    mock_boto.describe_organization.return_value = {
        "Organization": {
            "Id": "o-abc",
            "MasterAccountId": "111111111111",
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

    client.ensure_region_restriction_scp("my-scenario", ["us-east-1"], ["111"])

    mock_boto.attach_policy.assert_not_called()


def test_ensure_region_restriction_scp_updates_when_regions_change(org_client):
    """Updates SCP content when allowed regions have changed."""
    client, mock_boto = org_client
    mock_boto.get_paginator.return_value.paginate.return_value = [
        {"Policies": [{"Name": "awsbench-region-restrict-my-scenario", "Id": "p-exist"}]}
    ]
    mock_boto.list_targets_for_policy.return_value = {
        "Targets": [{"TargetId": "111", "Type": "ACCOUNT"}]
    }
    mock_boto.describe_policy.return_value = {"Policy": {"Content": '{"old": "content"}'}}
    mock_boto.enable_policy_type.side_effect = ClientError(
        {"Error": {"Code": "PolicyTypeAlreadyEnabledException", "Message": ""}}, "EnablePolicyType"
    )
    mock_boto.describe_organization.return_value = {
        "Organization": {
            "Id": "o-abc",
            "MasterAccountId": "111111111111",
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

    client.ensure_region_restriction_scp("my-scenario", ["us-east-1", "eu-west-1"], ["111"])

    expected_content = client._build_region_restriction_policy(["us-east-1", "eu-west-1"])
    mock_boto.update_policy.assert_called_once_with(PolicyId="p-exist", Content=expected_content)


def test_ensure_region_restriction_scp_no_update_when_regions_reordered(org_client):
    """Reordering the same region set must not trigger a redundant update_policy."""
    client, mock_boto = org_client
    mock_boto.get_paginator.return_value.paginate.return_value = [
        {"Policies": [{"Name": "awsbench-region-restrict-my-scenario", "Id": "p-exist"}]}
    ]
    mock_boto.list_targets_for_policy.return_value = {
        "Targets": [{"TargetId": "111", "Type": "ACCOUNT"}]
    }
    # Stored policy was built from one order; the rerun passes the reverse order.
    mock_boto.describe_policy.return_value = {
        "Policy": {"Content": client._build_region_restriction_policy(["eu-west-1", "us-east-1"])}
    }
    mock_boto.enable_policy_type.side_effect = ClientError(
        {"Error": {"Code": "PolicyTypeAlreadyEnabledException", "Message": ""}}, "EnablePolicyType"
    )
    mock_boto.describe_organization.return_value = {
        "Organization": {
            "Id": "o-abc",
            "MasterAccountId": "111111111111",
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

    client.ensure_region_restriction_scp("my-scenario", ["us-east-1", "eu-west-1"], ["111"])

    mock_boto.update_policy.assert_not_called()


def test_build_region_restriction_policy_structure(org_client):
    import json

    client, _ = org_client
    regions = ["us-west-2", "us-east-1"]
    result = client._build_region_restriction_policy(regions)

    policy = json.loads(result)
    assert policy["Version"] == "2012-10-17"
    assert len(policy["Statement"]) == 2

    stmt = policy["Statement"][0]
    assert stmt["Effect"] == "Deny"
    assert "NotAction" in stmt
    assert isinstance(stmt["NotAction"], list)
    assert stmt["Resource"] == "*"
    assert stmt["Condition"]["StringNotEquals"]["aws:RequestedRegion"] == ["us-east-1", "us-west-2"]
    assert policy["Statement"][1] == {
        "Sid": "DenyAccountSettingChanges",
        "Effect": "Deny",
        "Action": [
            "account:EnableRegion",
            "account:DisableRegion",
            "account:Put*",
            "account:Delete*",
        ],
        "Resource": "*",
    }


def test_build_region_restriction_policy_exempts_aws_mcp(org_client):
    """AWS MCP Server is regional-but-sparse; the envelope call must bypass the region fence."""
    import json

    client, _ = org_client
    policy = json.loads(client._build_region_restriction_policy(["ap-south-1"]))

    stmt = policy["Statement"][0]
    assert stmt["Sid"] == "DenyOutOfScopeRegions"
    assert "aws-mcp:*" in stmt["NotAction"]
    # The exemption is a NotAction carve-out, not a region widening: the fence itself is unchanged.
    assert stmt["Condition"]["StringNotEquals"]["aws:RequestedRegion"] == ["ap-south-1"]


# ── Region opt-in ──


@pytest.fixture()
def org_client_per_service():
    """Create an OrganizationsClient with one mocked boto3 client per service."""
    with patch("aws_bench.account_management.organizations.CredentialProvider") as mock_cred_cls:
        clients = {"organizations": MagicMock(), "account": MagicMock()}
        session = mock_cred_cls.get.return_value.session
        session.client.side_effect = lambda service, **_: clients[service]
        yield OrganizationsClient(), clients


def test_enable_account_management_access_enables_trusted_access(org_client_per_service):
    """Enables Organizations trusted access for the Account Management service principal."""
    client, clients = org_client_per_service

    client.enable_account_management_access()

    clients["organizations"].enable_aws_service_access.assert_called_once_with(
        ServicePrincipal="account.amazonaws.com"
    )


def test_get_region_opt_status_reads_member_account(org_client_per_service):
    """Reads the member account's status by AccountId and returns RegionOptStatus."""
    client, clients = org_client_per_service
    clients["account"].get_region_opt_status.return_value = {
        "RegionName": "eu-south-2",
        "RegionOptStatus": "DISABLED",
    }

    assert client.get_region_opt_status("222222222222", "eu-south-2") == "DISABLED"
    clients["account"].get_region_opt_status.assert_called_once_with(
        AccountId="222222222222", RegionName="eu-south-2"
    )


def test_enable_region_targets_member_account(org_client_per_service):
    """Requests opt-in for the member account by AccountId."""
    client, clients = org_client_per_service

    client.enable_region("222222222222", "eu-south-2")

    clients["account"].enable_region.assert_called_once_with(
        AccountId="222222222222", RegionName="eu-south-2"
    )
