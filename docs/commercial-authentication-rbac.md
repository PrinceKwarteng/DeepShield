# Commercial authentication, tenant isolation, and RBAC

This document defines the implemented authorization boundary for the DeepShield
Security Center. It is the reference for commercial browser sessions and
API-key-authenticated requests. UI visibility is informational; route and query
enforcement are authoritative.

## Identity model

DeepShield intentionally keeps platform and tenant identities separate:

- `AdminUser` represents a platform administrator. Its canonical internal role
  is `platform_admin`; the legacy `admin` value remains a compatibility alias
  until all databases have run the tenant-RBAC migration.
- `OrganizationUser` is an authenticating organization membership. It belongs
  to exactly one `Organization` and stores a password hash, canonical role,
  active state, setup state, last-login timestamp, and authorization version.
- A platform administrator is not an organization user and is never silently
  impersonated as one.

Existing organization-user rows are migrated to `invitation_pending` with no
password hash. They cannot authenticate until an authorized administrator
creates a credentialed membership through the supported workflow.

## Roles and permissions

Authorization uses stable lowercase role keys and permission keys. Display
labels are never authorization inputs.

| Role | Scope | Granted capabilities |
| --- | --- | --- |
| `platform_admin` | Platform/global or an explicitly selected organization | Every defined permission |
| `organization_admin` | Own organization | User administration; detections and review; investigations; audit; API credentials; model evidence; organization settings; reports |
| `security_manager` | Own organization | User directory; detections and review; investigations; audit; model evidence; reports |
| `security_analyst` | Own organization | Create/view/review detections; investigations; model evidence |
| `auditor` | Own organization | Read-only detections, investigations, audit, model evidence, and reports |
| `api_operator` | Own organization | Create/view detections and view/create/revoke API credentials |
| `read_only` | Own organization | Read-only detections, investigations, audit, model evidence, and safe settings |

The complete permission vocabulary is:

- `organizations.view_all`, `organizations.manage`
- `users.view`, `users.create`, `users.update`, `users.disable`,
  `users.assign_roles`
- `detections.create`, `detections.view`, `detections.review`
- `investigations.view`, `investigations.manage`
- `audit.view`
- `api_credentials.view`, `api_credentials.create`,
  `api_credentials.revoke`
- `models.view`, `models.manage`
- `system_health.view`
- `settings.view`, `settings.manage`
- `reports.export`

The single source of truth is `app/security/rbac.py`. New roles or permissions
must be added there and covered by role/route matrix tests.

## Authentication and session behavior

Organization users sign in at `/security-center/login` with organization slug,
email, and password. Authentication verifies all of the following before a
session is established:

1. The organization exists and is active.
2. The membership exists and is active.
3. The membership has a recognized organization role.
4. A password hash exists and the supplied password matches it.

Responses use one generic failure message. Successful login clears prior
session state, establishes a permanent 30-minute sliding session, records the
membership authorization version, updates last-login metadata, and writes a
commercial audit event. A setup-required user is restricted to password change
and logout until a policy-compliant replacement password is stored.

Every request reloads the user, organization, role, and authorization version.
Disabling a user or organization takes effect on the next request. Role,
password, and status mutations increment the authorization version, invalidating
older sessions. Logout clears all identity and tenant context.
Before clearing the browser session, logout also increments the authenticated
identity's authorization version; replaying a copied pre-logout signed session
therefore fails on the next protected request.

Flask's client-side signed session is used; no server-side session store or
device/session inventory is currently implemented. Production requires a
non-default secret of at least 32 characters and uses Secure, HttpOnly,
SameSite=Lax cookies. Redirect targets accept only root-relative internal
paths, preventing cross-origin redirects and HTTPS-to-HTTP downgrade targets.

The platform login at `/admin/login` is retained for research/platform
administration and accepts only an active platform administrator.

## Safe organization-user setup

There is no public signup and no simulated email invitation. An authorized
organization or platform administrator creates a membership with a name, email,
organization role, and server-generated temporary password. Only the hash is
stored. The temporary password is shown once in a `Cache-Control: no-store`
response and forces password change at first login.

Passwords must contain 12–256 characters, including lowercase, uppercase,
numeric, and symbol characters. Password confirmation is required when the user
changes the temporary password. Passwords are never accepted in URLs, logged,
stored in plaintext, or written to audit events.

Organization administrators can assign only organization roles. The
`platform_admin` role is not accepted by organization-user mutation routes.
Self-role and self-disable operations are rejected so an active session cannot
silently rewrite its own authority.

## Tenant context and object authorization

For an organization session, tenant context is always the authenticated user's
active `organization_id`. Form fields, query strings, JSON fields, and URL IDs
cannot override it.

For API requests, tenant context is always the organization attached to the
matched active API credential. The organization must also be active. A revoked
credential, orphaned credential, or credential for an inactive organization is
rejected with `401`.

Tenant-owned query roots are filtered before pagination, aggregation, search,
or detail lookup. Child records are loaded only after their parent detection has
passed the tenant filter. Cross-tenant object lookup returns `404` to avoid
confirming that the object exists. A valid identity without a route permission
receives `403` and an `UNAUTHORIZED_ACCESS_ATTEMPT` audit event.

## Platform-administrator boundary

A platform administrator can operate in global cross-organization scope because
that capability is granted only by the canonical platform role. The UI labels
this scope explicitly.

For tenant-specific operational inspection, the administrator selects an
organization through a CSRF-protected POST action. The organization is validated
server-side, stored as platform context, displayed in the workspace, and logged
as `PLATFORM_ORGANIZATION_CONTEXT_CHANGED`. Clearing context is also explicit
and audited. Normal organization users cannot select or change tenant context.
This mechanism changes query scope; it does not impersonate an organization
user.

## API credential lifecycle

Users with `api_credentials.view` see only name, organization (where platform
scope permits it), prefix, active state, created time, and last-used time. A
credential hash is never placed in a template context.

Creation requires `api_credentials.create`; tenant identity determines the
organization, while a global platform administrator must submit a validated
organization selection. A raw key is generated server-side, its SHA-256 hash and
prefix are persisted, and the raw key is shown once in a no-store response.
Creation is audited without the key or hash.

Revocation requires `api_credentials.revoke`, rechecks tenant ownership, marks
the credential inactive, and emits `API_CREDENTIAL_REVOKED`. Existing raw keys
cannot be retrieved.

API-key endpoints do not accept browser-session authentication and do not use
browser CSRF tokens. Their control is the credential header plus strict
credential-derived tenant scope.

## CSRF boundary

Every state-changing browser form uses a random session-bound CSRF token and a
constant-time comparison. This includes login, logout, first-password change,
user creation, role/status changes, credential creation/revocation, and platform
context changes. Missing or invalid tokens return the generic `400` error page.
GET filters never mutate state.

CSRF is disabled only in the default unit-test configuration for compatibility;
dedicated tests re-enable it and exercise missing, invalid, and valid tokens.
The `/api/v1` blueprint remains outside this browser-session CSRF mechanism.

## Security audit events

The commercial audit log records, as applicable:

- `COMMERCIAL_LOGIN_SUCCESS`, `COMMERCIAL_LOGIN_FAILED`, `COMMERCIAL_LOGOUT`
- `USER_CREATED`, `MEMBERSHIP_CREATED`, `USER_ENABLED`, `USER_DISABLED`,
  `MEMBERSHIP_DISABLED`, `USER_ROLE_CHANGED`
- `API_CREDENTIAL_CREATED`, `API_CREDENTIAL_REVOKED`
- `UNAUTHORIZED_ACCESS_ATTEMPT`
- `PLATFORM_ORGANIZATION_CONTEXT_CHANGED`

Events contain organization, actor type/id, event type, resource type/id, source
IP, and timestamp. Passwords, temporary passwords, API keys, key hashes, session
values, and CSRF tokens are excluded.

## Database migration

Migration `7c9e2a1f4b63` is additive. It adds authorization/session metadata to
platform and organization identities, maps legacy `admin`/`analyst` role values
to canonical keys, leaves existing membership credentials unset and pending,
and permits organization-less commercial audit records for failed login or
global platform activity. Organization slugs and membership emails are trimmed
and normalized to lowercase; the migration refuses to proceed if that would
merge case-variant identities. Case-insensitive unique indexes enforce the
invariant afterwards. SQLite connections explicitly enable foreign-key
enforcement. The upgrade does not drop research tables or commercial data.

Downgrading removes the new tenant identity fields and therefore requires
organization users to be re-onboarded after a later re-upgrade. Unknown legacy
roles are conservatively mapped to `read_only` and cannot be reconstructed.
The audit tenant column intentionally remains nullable on downgrade so global
security evidence is not deleted or assigned to a fabricated tenant.

SQLite remains the development database. A managed production database,
backups, migration rehearsal, and rollback procedure are deployment gates.

## Known limitations and production gates

- Login throttling is bounded in-process memory; use a distributed limiter and
  trusted-proxy-aware source identification in production.
- The retained research administrator login has a simpler process-local
  limiter; consolidate both login paths behind the distributed limiter before
  a multi-worker deployment.
- MFA, SSO/IdP federation, email delivery, password reset, invitation expiry,
  recovery codes, and device/session inventory are not implemented.
- Temporary-password handoff is an operator-mediated development workflow, not
  a production invitation channel.
- API credential expiry, granular credential scopes, rotation, and HSM/KMS-backed
  secret management are not implemented.
- No organization settings are persisted yet; the settings view exposes only
  supported non-secret runtime facts.
- Platform administrators are created through the protected CLI path; browser
  management of platform administrators is intentionally absent.
- Centralized security-event streaming, alerting, retention policy, and
  tamper-evident audit storage remain deployment work.
