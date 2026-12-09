"""Shared constants for the fast-scan discovery Lambda: its identity, config, and timeouts.

Home for the values shared across the fast-scan modules — the Lambda's name/role/runtime and
the three nested timeouts — so they live in one place instead of scattered literals. Values used
only inside one module (per-function retry counts, the zip file manifest, IAM policy ARNs, wire
keys) stay with their logic.

Closure-safe (pure values, no third-party deps): the in-Lambda handler imports from here, so this
module ships in the deployment zip.
"""

from __future__ import annotations

# --- Discovery Lambda identity and configuration -----------------------------------------------

LAMBDA_FUNCTION_NAME = "awsbench-fastscan-discovery"
LAMBDA_ROLE_NAME = "awsbench-fastscan-discovery-role"
# Optional permissions boundary for LAMBDA_ROLE_NAME (used only when the
# AWSBENCH_FASTSCAN_ROLE_BOUNDARY setting is true; see lambda_deploy.py).
#
# What it is: a customer-managed IAM policy with this exact name, in the management account (the
# account the role is created in; a boundary must live in the account of its role), at path "/",
# so its ARN is arn:<partition>:iam::<management-account-id>:policy/<this name>. The partition
# and account are taken from the deploying credentials' caller identity.
# aws-bench never creates, reads or changes it. Whoever administers the management account
# creates it before turning the setting on.
#
# What a boundary does: it is an upper limit, not a grant. For this role's identity-based
# permissions, the role can only do what both those policies AND the boundary allow, whatever is
# later attached to it or written into it. The role's own policies stay as before
# (AWSLambdaBasicExecutionRole plus the inline cross-account assume in lambda_deploy.py), so a
# boundary that allows at least the following leaves the scan unchanged:
#
#   {
#     "Version": "2012-10-17",
#     "Statement": [
#       {
#         "Sid": "WriteFastScanLambdaLogs",
#         "Effect": "Allow",
#         "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
#         "Resource": "arn:aws:logs:*:<management-account-id>:log-group:/aws/lambda/awsbench-*"
#       },
#       {
#         "Sid": "AssumeOrganizationAccessRole",
#         "Effect": "Allow",
#         "Action": "sts:AssumeRole",
#         "Resource": "arn:aws:iam::*:role/OrganizationAccountAccessRole"
#       }
#     ]
#   }
#
# The boundary ARN follows the partition of the deploying credentials, but every other ARN in
# the FastScan deploy and handler (the managed policy, the inline policy, the access role) is
# written for the commercial "aws" partition only, so this feature is not a partition switch.
# The first statement lets the Lambda write its CloudWatch logs; the second lets it assume the
# Organizations access role in the member accounts it scans. It needs nothing else: the scan's
# list and describe calls run on those member-account credentials, not on this role. A boundary
# that allows less makes the discovery Lambda fail: the handler returns the AccessDenied text in
# an error envelope that the scanner treats as a transient fault, so it shows up as repeated scan
# failures (retried with backoff) whose final message carries the AccessDenied text. One that
# allows more weakens the limit.
#
# What it does not limit: the boundary must allow sts:AssumeRole on the access role, or the
# assume is denied and every scan fails. Once the assume succeeds, the boundary does not
# constrain the member-account session the Lambda obtains with OrganizationAccountAccessRole.
# Also, a resource-based policy that grants access to the role-session ARN is not limited by the
# boundary's implicit deny.
LAMBDA_ROLE_BOUNDARY_POLICY_NAME = "awsbench-fastscan-discovery-boundary"
LAMBDA_HANDLER = "aws_bench.resource_management.fastscan.lambda_handler.handler"
LAMBDA_RUNTIME = "python3.12"
# 1 full vCPU is ~1769 MB; the sweep's wide thread pool does botocore response parsing (CPU
# work under the GIL), so it needs >= 1 vCPU, not 1024 MB (~0.57 vCPU).
LAMBDA_MEMORY_MB = 1769

# Assume-role credential lifetime for one scan. 900s is the STS minimum and outlives one invoke.
# The role is assumed unscoped (no session policy), matching the host scan path.
SCAN_ASSUME_ROLE_DURATION_S = 900

# --- Nested scan timeouts (ordered SCAN_SWEEP < LAMBDA_FUNCTION < HOST_INVOKE_READ) -------------
#
# One region's scan is bounded at three layers that must stay ordered:
#   SCAN_SWEEP_TIMEOUT_S        the lister sweep self-terminates and returns its partial result
#                              (pending listers recorded as failed).
#   LAMBDA_FUNCTION_TIMEOUT_S   the runtime must outlive the sweep long enough to serialize and
#                              return that result before the process is hard-killed.
#   HOST_INVOKE_READ_TIMEOUT_S  the host's invoke read timeout must outlive the Lambda run, or a
#                              healthy long scan is abandoned mid-flight (and keeps running
#                              server-side).
#
# Each outer layer is the previous plus a positive margin, so the ordering holds by construction.

SCAN_SWEEP_TIMEOUT_S = 420.0

# Seconds the Lambda runtime is given beyond the sweep budget to serialize and return the result.
# Private: only an input to LAMBDA_FUNCTION_TIMEOUT_S below, not consumed elsewhere.
_LAMBDA_SHUTDOWN_MARGIN_S = 60
LAMBDA_FUNCTION_TIMEOUT_S = int(SCAN_SWEEP_TIMEOUT_S) + _LAMBDA_SHUTDOWN_MARGIN_S

# Seconds the host invoke waits beyond the Lambda timeout so it never abandons a running scan.
# Private: only an input to HOST_INVOKE_READ_TIMEOUT_S below, not consumed elsewhere.
_INVOKE_ROUNDTRIP_MARGIN_S = 40
HOST_INVOKE_READ_TIMEOUT_S = LAMBDA_FUNCTION_TIMEOUT_S + _INVOKE_ROUNDTRIP_MARGIN_S
