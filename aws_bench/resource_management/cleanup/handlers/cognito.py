"""Cognito user pool cleanup handler.

Cognito refuses to delete an ``AWS::Cognito::UserPool`` that still has a domain:
CCAPI ``DeleteUserPool`` fails with "User pool cannot be deleted. It has a domain
configured that should be deleted first." The fast scan does not list
``AWS::Cognito::UserPoolDomain``, so nothing else removes the domain, and the
region's reset fails on the pool.

This prepare handler deletes the pool's prefix domain (``Domain``) and custom
domain (``CustomDomain``) and waits until the pool reports neither, so the
subsequent CCAPI ``DeleteUserPool`` succeeds.
"""

from __future__ import annotations

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from aws_bench.logging.logger import get_logger
from aws_bench.resource_management.ccapi.models import Resource
from aws_bench.resource_management.cleanup.handler_registry import resource_handler
from aws_bench.resource_management.cleanup.models import HandlerResult, HandlerStatus
from aws_bench.resource_management.utils.polling import wait_until
from aws_bench.utils.concurrent import build_client

logger = get_logger(__name__)

# A prefix domain clears within seconds. A custom domain also removes its
# CloudFront distribution, which can take minutes. Bounded so a stuck domain
# fails the pool's delete loudly instead of hanging the sweep.
_DOMAIN_DELETE_TIMEOUT = 300
_DOMAIN_POLL_INTERVAL = 10

_NOT_FOUND = "ResourceNotFoundException"


def _result(resource: Resource, status: HandlerStatus, message: str) -> HandlerResult:
    return HandlerResult(
        resource_id=resource.identifier,
        resource_type=resource.type,
        action="prepare",
        status=status,
        message=message,
    )


def _pool_domains(cognito, pool_id: str) -> list[str]:
    """Return the pool's prefix and custom domains (raises ClientError/BotoCoreError)."""
    pool = cognito.describe_user_pool(UserPoolId=pool_id).get("UserPool", {})
    return [d for d in (pool.get("Domain"), pool.get("CustomDomain")) if d]


@resource_handler("AWS::Cognito::UserPool", role="prepare")
def _prepare(resource: Resource, session: boto3.Session) -> HandlerResult:
    """Delete the user pool's domains so the pool becomes deletable.

    Returns SUCCESS once the pool has no domain (or had none); SKIPPED if the pool
    is already gone; FAILED on any other error or if a domain does not clear in time.
    """
    pool_id = resource.identifier
    cognito = build_client(session, "cognito-idp")
    try:
        domains = _pool_domains(cognito, pool_id)
    except ClientError as e:
        if e.response.get("Error", {}).get("Code", "") == _NOT_FOUND:
            return _result(resource, HandlerStatus.SKIPPED, "User pool not found")
        logger.warning("Could not describe Cognito user pool '%s': %s", pool_id, e)
        return _result(resource, HandlerStatus.FAILED, f"describe_user_pool failed: {e}")
    except BotoCoreError as e:
        logger.warning("Could not describe Cognito user pool '%s': %s", pool_id, e)
        return _result(resource, HandlerStatus.FAILED, f"describe_user_pool failed: {e}")

    if not domains:
        return _result(resource, HandlerStatus.SUCCESS, "No domain to delete")

    for domain in domains:
        try:
            cognito.delete_user_pool_domain(Domain=domain, UserPoolId=pool_id)
            logger.debug("Deleted Cognito domain %s (pool %s)", domain, pool_id)
        except ClientError as e:
            if e.response.get("Error", {}).get("Code", "") == _NOT_FOUND:
                continue
            logger.warning("Could not delete Cognito domain %s (pool %s): %s", domain, pool_id, e)
            return _result(
                resource, HandlerStatus.FAILED, f"delete_user_pool_domain {domain} failed: {e}"
            )
        except BotoCoreError as e:
            logger.warning("Could not delete Cognito domain %s (pool %s): %s", domain, pool_id, e)
            return _result(
                resource, HandlerStatus.FAILED, f"delete_user_pool_domain {domain} failed: {e}"
            )

    # DeleteUserPool fails while the pool still reports a domain, so wait for it
    # to clear before letting the CCAPI delete proceed.
    def _domains_cleared() -> bool:
        try:
            return not _pool_domains(cognito, pool_id)
        except ClientError as e:
            if e.response.get("Error", {}).get("Code", "") == _NOT_FOUND:
                return True
            raise

    if not wait_until(
        _domains_cleared, timeout=_DOMAIN_DELETE_TIMEOUT, interval=_DOMAIN_POLL_INTERVAL
    ):
        return _result(
            resource, HandlerStatus.FAILED, "User pool domain did not clear within timeout"
        )

    return _result(resource, HandlerStatus.SUCCESS, f"Deleted {len(domains)} domain(s)")
