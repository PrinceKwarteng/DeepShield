# DeepShield enterprise interface

This document defines the reusable interface patterns for the commercial
security workspace. The design is intentionally restrained: hierarchy,
alignment, and evidence provenance take priority over decorative effects.

## Product language

- A model output is a **classification**, not a fraud or identity decision.
- Confidence is a model score, not certainty.
- Successful processing is distinct from a low-risk result.
- `MODEL REQUIRED`, `UNAVAILABLE`, and `INSUFFICIENT EVIDENCE` must never be
  displayed as safe outcomes.
- Metrics, trends, service states, organizations, users, and audit events must
  come from current application or persisted database state.
- Artifact-file presence is a configuration fact, not proof that a model can
  load or complete inference.

## Design tokens

The tokens live at the top of `static/css/styles.css` and use the `--ds-`
prefix. Core surfaces use layered navy values:

- `--ds-bg`: application background
- `--ds-sidebar`: navigation background
- `--ds-surface`: primary content surface
- `--ds-surface-elevated`: elevated or selected surface
- `--ds-border`: standard divider
- `--ds-text-primary`, `--ds-text-secondary`, `--ds-text-muted`: text hierarchy
- `--ds-accent`: primary DeepShield action and focus color
- `--ds-success`, `--ds-warning`, `--ds-danger`, `--ds-info`: semantic states

Semantic colors are reserved for meaning. They are not general decoration.

## Layout

Public pages use a compact product header and a centered content column.
Authenticated commercial and administrative pages share one shell:

- 260-pixel desktop sidebar
- compact sticky top bar
- maximum-width main workspace
- off-canvas sidebar below 900 pixels

Analyst and audit screens may be information-dense. Executive summaries should
remain scannable and should not expose raw implementation details by default.

## Components

- `.page-header`: page title, context, and at most one primary contextual action.
- `.metric-grid` / `.metric`: current persisted values only; no invented change
  percentages.
- `.data-panel`: a bounded operational section, not a wrapper for every value.
- `.ds-table`: compact tabular evidence with a caption and `.table-scroll`
  wrapper.
- `.status-badge`: short semantic state; always pair color with readable text.
- `.filters`: labeled, reusable GET filters that preserve server-side behavior.
- `.detail-list`: key/value provenance or configuration.
- `.empty-state`: explains what is absent and what real activity will populate it.
- `.unavailable-state`: explains the missing service, model, or backend control.
- `.notice`: non-modal success, warning, or error feedback.

Buttons use verbs that describe a real action. Disabled or unavailable controls
must explain the backend capability that is missing.

## Accessibility

- Use semantic landmarks, tables, headings, labels, and time elements.
- Every data table needs a caption, including visually hidden captions.
- Status meaning must be written in text rather than communicated by color alone.
- Focus uses the global high-contrast focus ring.
- Mobile navigation exposes `aria-expanded` and closes with Escape.
- A closed mobile drawer is inert and hidden from assistive technology; resize
  transitions must never leave the workspace inert.
- Dynamic form state uses `aria-busy` or an `aria-live` region.
- Motion is suppressed when `prefers-reduced-motion` is enabled.
- Core navigation and native file intake remain usable without JavaScript.

## Security and privacy

- Commercial operational pages require an active `admin`-role session. Stored
  role labels are not treated as implemented tenant RBAC.
- The public Security Center entry does not expose organizations, detections,
  audit events, credentials, or model artifacts.
- API credentials display only a stored prefix with masking; hashes and full
  credentials never enter template context.
- Raw uploaded media is not linked from operational tables.
- Error pages expose no stack trace or internal configuration.
- Production startup rejects the development session secret, and post-login
  redirects are restricted to the same origin.

## Review checklist

Before a frontend milestone is complete:

1. Render all public, audio, admin, and commercial routes.
2. Review desktop and mobile layouts for overflow, spacing, and focus behavior.
3. Confirm every displayed metric and status has a real source.
4. Search for misleading security language and unsupported claims.
5. Run the full automated test suite.
6. Review the Git diff and stage only intended source, templates, documentation,
   and tests.
