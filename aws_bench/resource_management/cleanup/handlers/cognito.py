"""Cognito user pool cleanup handler.

Cognito refuses to delete an ``AWS::Cognito::UserPool`` that still has a domain:
CCAPI ``DeleteUserPool`` fails with "User pool cannot be deleted. It has a domain
configured that should be deleted first." The fast scan does not list
``AWS::Cognito::UserPoolDomain``, so nothing else removes the domain, and the
region's reset fails on the pool. ``DeleteUserPool`` also fails while the pool's
``DeletionProtection`` is ``ACTIVE``.

This prepare handler turns off the pool's deletion protection, deletes its prefix
domain (``Domain``) and custom domain (``CustomDomain``), and waits until the pool
reports neither, so the subsequent CCAPI ``DeleteUserPool`` succeeds. The reset
only deletes pools outside the post-setup baseline, so the protection it turns
off belongs to a pool that an agent created during the trial.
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


def _describe_pool(cognito, pool_id: str) -> dict:
    """Return the pool's description (raises ClientError/BotoCoreError)."""
    return cognito.describe_user_pool(UserPoolId=pool_id).get("UserPool", {})


def _pool_domains(pool: dict) -> list[str]:
    """Return the pool's prefix and custom domains."""
    return [d for d in (pool.get("Domain"), pool.get("CustomDomain")) if d]


def _error_code(e: ClientError) -> str:
    return e.response.get("Error", {}).get("Code", "")


@resource_handler("AWS::Cognito::UserPool", role="prepare")
def _prepare(resource: Resource, session: boto3.Session) -> HandlerResult:
    """Turn off deletion protection and delete the domains so the pool becomes deletable.

    Returns SUCCESS once the pool is unprotected and has no domain (or already was);
    SKIPPED if the pool is already gone; FAILED on any other error or if a domain
    does not clear in time.
    """
    pool_id = resource.identifier
    cognito = build_client(session, "cognito-idp")
    try:
        pool = _describe_pool(cognito, pool_id)
    except ClientError as e:
        if _error_code(e) == _NOT_FOUND:
            return _result(resource, HandlerStatus.SKIPPED, "User pool not found")
        logger.warning("Could not describe Cognito user pool '%s': %s", pool_id, e)
        return _result(resource, HandlerStatus.FAILED, f"describe_user_pool failed: {e}")
    except BotoCoreError as e:
        logger.warning("Could not describe Cognito user pool '%s': %s", pool_id, e)
        return _result(resource, HandlerStatus.FAILED, f"describe_user_pool failed: {e}")

    actions: list[str] = []
    if pool.get("DeletionProtection") == "ACTIVE":
        # UpdateUserPool resets every setting it is not given. That is safe here,
        # because the pool is deleted right after this handler.
        try:
            cognito.update_user_pool(UserPoolId=pool_id, DeletionProtection="INACTIVE")
            logger.debug("Turned off deletion protection on Cognito pool %s", pool_id)
            actions.append("turned off deletion protection")
        except ClientError as e:
            if _error_code(e) == _NOT_FOUND:
                return _result(resource, HandlerStatus.SKIPPED, "User pool not found")
            logger.warning("Could not turn off deletion protection on '%s': %s", pool_id, e)
            return _result(resource, HandlerStatus.FAILED, f"update_user_pool failed: {e}")
        except BotoCoreError as e:
            logger.warning("Could not turn off deletion protection on '%s': %s", pool_id, e)
            return _result(resource, HandlerStatus.FAILED, f"update_user_pool failed: {e}")

    domains = _pool_domains(pool)
    if not domains:
        message = "; ".join(actions) if actions else "Nothing to prepare"
        return _result(resource, HandlerStatus.SUCCESS, message)

    for domain in domains:
        try:
            cognito.delete_user_pool_domain(Domain=domain, UserPoolId=pool_id)
            logger.debug("Deleted Cognito domain %s (pool %s)", domain, pool_id)
        except ClientError as e:
            if _error_code(e) == _NOT_FOUND:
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
            return not _pool_domains(_describe_pool(cognito, pool_id))
        except ClientError as e:
            if _error_code(e) == _NOT_FOUND:
                return True
            raise

    if not wait_until(
        _domains_cleared, timeout=_DOMAIN_DELETE_TIMEOUT, interval=_DOMAIN_POLL_INTERVAL
    ):
        return _result(
            resource, HandlerStatus.FAILED, "User pool domain did not clear within timeout"
        )

    actions.append(f"deleted {len(domains)} domain(s)")
    return _result(resource, HandlerStatus.SUCCESS, "; ".join(actions))
