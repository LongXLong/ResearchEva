# Historical acceptance scope

This release-facing summary condenses internal workstation records from November 2026. It is historical documentation, not a new test report for this translated release. Current checks and real model runs are listed in [VALIDATION.md](../docs/VALIDATION.md).

## Integration and persistence

The original 10 fidelity tests passed before and after integration. Local checks covered independent module startup, missing-material handling, per-module reruns, immutable report downloads, old-task import, progress polling, worker recovery, interrupted-process cleanup, and combined report export. Successful assessment displays in these early checks used explicitly marked sample artifacts; real CLI invocations exercised failure paths against a local endpoint.

## Credentials and connections

Historical checks covered encrypted credential storage, trusted-origin administration, management tokens, Host validation, independent keys for shared endpoints, concurrent tasks, role-specific child environments, novelty reasoning/construction routing, immutable model snapshots, disabled credentials, and redaction. Connection probes rejected redirects, empty responses, and invalid model replies. Catalog checks covered discovery, manual models, stale responses, key rotation, and preserved task selections.

The second credential-review round reported 47 backend tests, followed by browser checks growing from 16 to 21 assertions as file-picker and shared-input regressions were added. Later model-discovery checks reported 41 backend tests, 9 Node checks, 15 connection-browser checks, and 22 settings-browser checks. These totals describe separate historical suites and must not be added together as independent cases.

## Installation and process lifecycle

Historical Windows checks covered editable package installation, virtual-environment entry points, synthetic PDF/tree-sitter parsing, DPAPI round trips, writable directories, explicit port conflicts, Unicode/space-containing paths, dependency synchronization, custom data directories, partial-service recovery, active-task shutdown protection, and cleanup after startup failures. Later integration regressions reported 42 passing tests after worker-claim and entry-point fixes.

## Limits of the historical evidence

The early acceptance work did not complete a successful real three-module assessment. Local recorder endpoints used synthetic credentials and cannot establish external provider availability or output quality. Full literature retrieval and landscape construction, isolated script execution, remote tunnel behavior, and non-Windows credential fallback were not fully validated. Internal machine paths and transient screenshots are not included in this public summary.
