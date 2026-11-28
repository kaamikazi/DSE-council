# Corporate actions

The registry supports cash/stock dividends, bonus shares, rights, splits, reverse splits, symbol changes, mergers, delistings, and suspensions, including announcement, ex, record, and effective dates. Evidence, verification, adjustment factor, affected datasets, and review decision are retained.

Large discontinuities are only `corporate_action_suspected`. Inferred events cannot be automatically verified or approved. Adjusted and unadjusted series must remain explicitly labeled.

[Corporate-action recovery](CORPORATE_ACTION_RECOVERY.md) populates the suspected tier from
local evidence, by reading the adjustment factor implied between a symbol's adjusted and
unadjusted series. It recovers effective dates and factors only; it never names an action
type, and every candidate it emits is `corporate_action_suspected` awaiting review.
