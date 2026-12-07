"""Create the aws-bench access role in member accounts that predate it.

aws-bench names ``ORG_ACCESS_ROLE`` in every ``CreateAccount`` call. Accounts it created
before that carry only ``LEGACY_ORG_ACCESS_ROLE``. ``ensure_access_role`` gives such an
account the same role, with the same trust and permissions, through one legacy session.
"""

from __future__ import annotations

import json

from botocore.exceptions import ClientError

from aws_bench.account_management.constants import LEGACY_ORG_ACCESS_ROLE, ORG_ACCESS_ROLE
from aws_bench.logging.logger import get_logger
from aws_bench.utils.credentials_provider import CredentialProvider, build_session_name

logger = get_logger(__name__)

# The policy Organizations attaches to the role it creates in a new member account.
ACCESS_ROLE_POLICY_ARN = "arn:aws:iam::aws:policy/AdministratorAccess"


def access_role_trust_policy(management_account_id: str) -> str:
    """Return the trust policy Organizations gives a new account's access role."""
    return json.dumps(
        {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": {"AWS": f"arn:aws:iam::{management_account_id}:root"},
                    "Action": "sts:AssumeRole",
                }
            ],
        }
    )


def ensure_access_role(cred_provider: CredentialProvider, account_id: str) -> bool:
    """Create ``ORG_ACCESS_ROLE`` in ``account_id`` when only the legacy role exists.

    Idempotent. Returns True when this call created the role.
    """
    if cred_provider.resolve_access_role(account_id) == ORG_ACCESS_ROLE:
        return False

    session = cred_provider.get_session_for_account(
        account_id,
        LEGACY_ORG_ACCESS_ROLE,
        build_session_name("session", account_id[-6:]),
    )
    iam = session.client("iam")
    try:
        iam.create_role(
            RoleName=ORG_ACCESS_ROLE,
            AssumeRolePolicyDocument=access_role_trust_policy(
                cred_provider.get_caller_account_id()
            ),
        )
        created = True
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") != "EntityAlreadyExists":
            raise
        created = False
    iam.attach_role_policy(RoleName=ORG_ACCESS_ROLE, PolicyArn=ACCESS_ROLE_POLICY_ARN)

    cred_provider.wait_for_role(account_id, ORG_ACCESS_ROLE)
    cred_provider.remember_access_role(account_id, ORG_ACCESS_ROLE)
    if created:
        logger.info(f"Created access role {ORG_ACCESS_ROLE} in account {account_id}")
    return created
