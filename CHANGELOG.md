# Changelog

All notable changes to this project are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); this project uses semantic versioning.

## [Unreleased]

### Fixed — B28: an expired Robinhood login masqueraded as "no contracts today"

- On 2026-12-09 the 7-day Robinhood session expired. `feed_health` reported `NO_TODAY_EXPIRY`,
  `spy_xsp_zero_dte` reported "chain too thin (iv:0 oi:0)" and rolled onto tomorrow's book, and
  `morning_brief` returned null levels with no reason. robin_stocks turns a 401 into `None`/`[None]`,
  which read as an empty market.
  - **Session probe.** When Robinhood comes back empty (no chain_id, no instruments, or zero IV *and*
    zero OI), `_rh_check_session` makes one cheap authenticated call (cached 30s). A dead login now
    raises `SESSION_EXPIRED` with the re-auth command; a live one keeps the old message.
  - **Shared login.** traders-edge and robinhood-local already share `~/.robinhood/robinhood.pickle`,
    but this server latched its in-memory token forever. It now records the pickle's mtime at login
    and reloads when `rh_reauth.py` or robinhood-local rewrites it, so one re-auth fixes both with
    no Claude Desktop restart.
  - **`feed_health`** reports `rhChain.verdict = SESSION_EXPIRED` (with `since` and `action`).
    **`morning_brief`** adds `levels.error` / `levels.action` whenever levels are null.
    **`zero_dte_exposure`**, when CBOE is also down, names the login as the cause.
  - **`spy_xsp_zero_dte`** asks for today's expiry directly before consulting RH's chain-level
    `expiration_dates`, which intermittently omits the same-day expiry (the SPXW path has avoided
    this since July). A dead login returns `error` + `action` instead of rolling to another date.
  - Null-safe `chain_id` probes for SPXW, SPY and XSP (`[None]` no longer null-derefs).
- `test_b28_rh_session.py` (19 offline probes) joins `run_offline_tests.sh`. `test_spy_xsp.py`'s stub
  now refuses unlisted dates, as Robinhood does, so its nearest-expiry cases still exercise the fallback.

### Fixed — B27: CBOE's delayed-quote CDN went 403 and took the vol gauges and feed_health with it

- On 2026-12-07 `cdn.cboe.com/api/global/delayed_quotes/*` began answering **403 Forbidden**
  (redirecting to `cdn-api.cboe.com`). The 0DTE maps were unaffected (Robinhood live chain is
  primary since B3), but four things broke:
  - **Vol indices** (`vix_complex`, `vix_term_structure`, `regime_classifier`, `morning_brief` vol)
    all went null. `_vol_index` now falls back to E*TRADE's real-time index quotes, then Robinhood's
    index endpoint, in one batched call. CBOE is negative-cached for 5 minutes after a failure so
    it is not hammered. E*TRADE carries VIX, VIX9D, VIX3M and VVIX; **VIX1D and SKEW stay null**
    rather than being guessed. Each value now carries its `source`, and `asof` names it.
  - **`feed_health`** returned `DOWN` before probing the Robinhood chain the maps actually use.
    It now marks only the `cboeChain` feed DOWN and judges `compositeVerdict` on RH + a live SPX print.
  - **`traders_edge_status`** now reports the RH live-chain fallback when CBOE is unreachable.
  - **All-expiration GEX** (`gamma_exposure` without `zero_dte`) falls back to today's RH SPXW book
    with an explicit `freshness.scopeFallback` note instead of erroring.
- `test_b27_cboe_down.py` (9 offline probes) joins `run_offline_tests.sh`.
- Known, unrelated: `test_b24_morning_brief.py` has two failing probes that also fail on the
  pre-B27 file (backup `traders_edge_mcp.py.bak-cboe403-20261207`).

### Added — `spy_xsp_zero_dte`: SPY's and XSP's own 0DTE maps

- **`spy_xsp_zero_dte(symbol="SPY"|"XSP", expiration=None)`** maps a symbol's OWN 0DTE book from its
  Robinhood chain with the same math as `zero_dte_exposure` (GEX, flip, call/put walls, max pain,
  ATM-straddle expected move) and adds `spxMap`: the SPX/SPXW 0DTE levels in the symbol's price terms.
  XSP is SPX/10 by definition. SPY's ratio is measured: E*TRADE's SPX and SPY prints when both carry the
  same quote status (`printCheck`), else both parity spots from the same snapshot.
- Defaults to today's expiry and falls back to the nearest one with a note. Flags a thin book (under
  20,000 contracts open in the +/-10% strike window), which XSP usually is: lean on `spxMap` there.
- Degrades in pieces: a failed own-book read still returns `spxMap`, and a failed SPX map still returns
  the own book. Read-only; no order path.
- `spxMap` reads `zero_dte_exposure`'s `expiration: "today"` as today's date. Read literally, it put a false
  "different book" note on every live 0DTE call (caught on the first live run, 2026-12-08).
- `test_spy_xsp.py` (31 offline checks, stubbed broker) joins `run_offline_tests.sh`.

### Fixed — B16: the discipline gate was measuring gross dollars against a net target

- **`should_i_trade`** ran on the fee-less FIFO round-trip sum while `daily_target` and
  `realized_pnl` had always used `feeInclusiveRealized$`. Robinhood options are commission-free but
  pass a per-contract regulatory fee, so the two figures diverge by roughly $4 per round trip — and
  the gate compared the larger one against a net target. On 2026-08-17 it returned
  `STOP / PAST_TARGET` at $556.68 gross when the authoritative figure was $523.36, i.e. **64 cents
  short** of the $524 target. 2026-08-13 had the same signature ($557.76 gross / $521.52 net).
  The error scales with trip count (~$67 on a 16-trip day), so it was largest on exactly the
  high-trip sessions the logged history flags as the losing profile.
- **`_day_fills_sync`** now totals the day's regulatory/exchange fees into `meta["fees$"]`, counted
  once per *order* (cf. B7) and only for orders that contributed a fill on that date — computed off
  orders already being paged, so the gate runs on net P&L without a second Robinhood round trip.
- **`_apply_fees`** allocates that total back onto individual round trips pro-rata by contract
  quantity. Because the fee is per-contract this is the correct model, not an approximation: the
  total is exact and only the intraday *timing* of the drag is smoothed. `_build_curve` therefore
  yields a genuine net running curve, so the give-back/peak test is net-to-net rather than a mixed
  comparison. Fees on legs still open at call time spread across completed trips, biasing the
  running net mildly conservative — the correct direction of error for this gate.
- **`strict` cross-check** now reconciles against `feeInclusiveRealized$`. Left on the fee-less
  figure it would have disagreed by exactly the day's fees on every call and raised
  `DATA_INCOMPLETE` on a healthy tape.

### Added

- **`NEAR_TARGET` verdict band** (`near_target_frac`, default `0.90`; env `TE_NEAR_TARGET_FRAC`).
  Moving the gate gross → net makes it fire *later*, i.e. strictly more permissive: the gross bug
  had been supplying an accidental buffer. `NEAR_TARGET` restores that margin deliberately, mapping
  to `CAUTION` rather than `GO` once net P&L reaches 90% of target. Both 2026-08-17 and 2026-08-13
  now return `CAUTION` instead of a false `STOP`.
- `should_i_trade` reports `realizedGross$` and `fees$` alongside `realized$` (now net), so a reason
  string can never again quote one basis while the verdict is computed on the other.
- `daily_pnl_curve` reports `fees$` and `realizedNet$`; its curve stays gross for session-store
  continuity with existing history.

## [0.10.0] - 2026-07-03

### Added — 2 tools (68 -> 70), local technical engine

**Per-stock technical read**
- **`equity_technicals`** — local, deterministic per-stock trend/momentum engine. Pulls ~1y of daily
  closes from Robinhood and computes EMA(20/50/200) + slopes, RSI-14 (Wilder), MACD(12/26/9),
  TRIX(15/9), and Bollinger(20,2) + %B, then folds them into a **Trend** score and a **Momentum**
  score (each -2..+2) plus flags (exhaustion, bearish, rebound, death cross, stretch-vs-EMA20).
  Descriptive only — no buy/sell prescription. Needs >=35 bars. Indicator math is a clean-room
  reimplementation of public-domain formulas, validated bit-for-bit against a reference.

**Cross-asset regime**
- **`market_internals`** — cross-asset regime read (macro-pillar port). Uses 8 ETFs
  (SPY, RSP, IWM, HYG, LQD, TLT, XLY, XLP) with the 2s10s spread auto-filled from FRED (`T10Y2Y`,
  falling back to `DGS10 - DGS2`, else redistributing that component's weight). Returns a composite
  (-1..+1), pillar score (-2..+2), regime label, inflationary flag, SPY/TLT correlation, and
  per-component detail. Complements `regime_classifier` rather than replacing it.

### Changed
- **`watchlist_radar`** — now computes per-symbol technicals from the same 1y history batch and adds
  `trendScore`, `momentumScore`, `exhaustion`, `rebound`, and `deathCross` to each row, so a saved
  list is scanned for technical posture alongside earnings/ex-div catalysts in one pass.

## [0.9.0] - 2026-07-03

### Added — 5 tools (63 -> 68), Robinhood-native

**Realized P&L & reconciliation**
- **`realized_pnl`** — authoritative realized-P&L check that reconciles the FIFO reconstruction
  (`daily_pnl_curve` / `tax_summary`) against a fee-inclusive round-trip figure, and — when
  `RH_PNL_HUB_URL` is set — Robinhood's official PnL-hub ("Wormhole") payload. The `reconciliation`
  block isolates where the numbers disagree: fees (the reconstruction uses `net_amount` and does not
  subtract regulatory/ORF fees), expiries/assignments, and unpaired open legs. `feeInclusive$` is the
  authoritative figure until the hub endpoint is supplied.

**Live index data**
- **`index_quote`** — live SPX / VIX / NDX index levels straight from Robinhood marketdata (instrument
  IDs resolved and cached; endpoint pinnable via `RH_INDEX_QUOTE_URL`). A real-time print to de-stale
  the ~15-min-delayed CBOE chain.

**Watchlist & fundamentals**
- **`watchlist_radar`** — catalyst radar across a named Robinhood watchlist: next earnings (BMO/AMC)
  and projected next ex-dividend per name, flagged inside a window, plus P/E and yield, ranked by
  nearest event. Turns a saved list into one binary/assignment-risk scan.
- **`earnings_results`** — per-symbol trailing earnings: EPS actual vs estimate, surprise ($ and %),
  report date and timing, ~8 quarters (Robinhood `get_earnings`).
- **`equity_fundamentals`** — per-symbol snapshot: P/E, P/B, market cap, shares, dividend yield,
  52-week range, sector/industry, and a short profile (Robinhood `get_fundamentals`); up to 10 symbols.

### Changed
- **`daily_target`** — now sources today's realized P&L from the fee-inclusive Robinhood round-trip
  figure (`_rh_realized_today`) instead of the Alpaca equity-minus-last-equity proxy; Alpaca remains a
  labeled fallback when the RH session is unavailable, and the `source` field reports which was used.
- **`spot_blend`** — when no `basis` is passed, calibrates the SPY→SPX basis against the live SPX index
  print from `index_quote` (`basisSource: "rh_index (SPX print)"`), falling back to the chain-derived
  auto-basis; adds `spxIndexLive` to the output.

### Notes
- The Robinhood PnL-hub (`RH_PNL_HUB_URL`) and index-quote (`RH_INDEX_QUOTE_URL`) endpoints are
  undocumented; both are optional and pinnable, and fail gracefully to the reconstruction / SPY-parity
  path so nothing breaks when they are unset.

## [0.8.0] - 2026-06-20

### Added — 14 tools (48 -> 62)

**Daily workflow**
- **`morning_brief`** — pre-open command center: regime + posture, key 0DTE levels (spot, expected
  move, gamma flip, call/put walls, max-pain), vol complex, high-impact econ events, holdings earnings
  within ~7 days, last session result, and the discipline reset. Pure composition of existing tools.
- **`eod_wrap`** — end-of-day wrap: realized vs target, discipline adherence (stop-at-target vs
  give-back), closing levels, and a snapshot logged to SQLite history.
- **`weekly_review`** — week realized P&L vs the `weekly_target` config: Mon-Fri breakdown, best/worst
  day, win rate, progress to goal.
- **`tilt_detector`** — scans a session trade sequence for tilt signatures: revenge sizing, rushing
  (shrinking entry gaps), intraday win-rate decay, and trading after a give-back from peak.

**Wheel & income**
- **`wheel_tracker`** — lifetime wheel scorecard for a symbol: net premium (calls + puts), contracts
  sold to open, buy-to-close cost, cycles, shares/avg cost, and effective basis after premium.
- **`covered_call_writer`** — fresh covered calls to write on a holding: OTM strikes near a target
  delta ranked by annualized yield, contracts covered, and earnings/ex-dividend-before-expiry flags.
- **`csp_finder`** — cash-secured puts to sell: OTM strikes near a target delta ranked by annualized
  yield on cash secured, with cash required per contract and an earnings flag.
- **`dividend_calendar`** — projected next ex-dividend dates for holdings (last ex-date + frequency
  estimated from yield/dps/price), with cadence, dividend/share, and yield.

**Risk analytics**
- **`correlation_matrix`** — daily-return correlation across holdings (pairwise matrix, per-name
  average, most/least correlated pairs, portfolio average) via Robinhood stock historicals.
- **`account_growth`** — risk/return profile of current holdings (total return, CAGR, annualized vol,
  max drawdown, rough Sharpe). NOTE: Robinhood removed the portfolio-equity-history endpoint, so this
  values *current* holdings back through price history — the current allocation profile, not actual
  past account equity (clearly labeled in output).

**0DTE execution & tax**
- **`spot_blend`** — de-stales the gamma map: compares the ~15-min-delayed CBOE chain spot to a live
  SPY-implied SPX (SPX is not quoted on Robinhood) and flags gamma-flip/wall crossings since the
  snapshot. SPYx10 carries a ~20-40pt dividend basis to SPX; a `basis` param calibrates it.
- **`pcs_sizer`** — sizes an SPX put credit spread (ASD 0DTE PCS): short put nearest a target delta,
  long put a width below, with net credit, max loss, breakeven, return-on-risk, and approximate POP.
- **`event_risk_radar`** — high-impact econ events + holdings earnings merged into one forward
  timeline flagged by what you hold.
- **`estimated_tax`** — estimated set-aside on realized trading gains (YTD short/long-term options P&L
  x marginal federal + Georgia rates) with a quarterly figure. Trading gains only; not tax advice.

## [0.7.0] - 2026-06-20

### Added
- **User config file (`config.json`) + `trading_config` tool** — goals/discipline settings
  (`daily_target`, `giveback_frac`, `rapid_reentry_secs`, `late_session_et`, `roll_delta`, `roll_dte`,
  …) are read from a JSON file next to the server with live reload (no restart). Precedence: env var >
  config.json > built-in default. `trading_config` shows / sets / resets keys.
- **`discipline_backtest`** — replays your historical fills through the stop-at-target rule and reports
  actual vs stop-at-target P&L, the after-target leak on losing days, win rate, expectancy, profit
  factor, best/worst day, an equity curve, and by-day-of-week / by-hour breakdowns.
- **`tax_summary`** — year-to-date realized options P&L (short vs long term, by month, gross
  gains/losses) plus identical-contract wash-sale candidates. CPA hand-off; not tax advice.
- **`snapshot_log` / `snapshot_history`** — log the current 0DTE state (spot, GEX, gamma flip,
  call/put walls, max-pain, expected move, VIX/VIX1D, regime) to local SQLite and read back the day's
  intraday drift (GEX migration). DB at `~/.trading/traders_edge.db` (override `TE_DB_PATH`).
- **`roll_candidates`** — roll-up-and-out suggestions for a covered call: candidate strikes/expiries
  with mark, delta, net credit vs closing the current call, and annualized yield. 48 tools total.

### Changed
- Discipline tools (`daily_target`, `daily_pnl_curve`, `daily_review`, `should_i_trade`) now resolve
  the daily target and the give-back / rapid-reentry / late-session thresholds from the live config.
- `_round_trips` now carries `expiry` and `option_id` per trip (contract identity for wash-sale logic).

## [0.6.0] - 2026-06-20

### Added
- **`covered_call_manager`** - scans Robinhood short-call positions: DTE, assignment probability
  (delta), premium captured vs extrinsic remaining, annualized yield, share-coverage check,
  earnings-before-expiry risk flag, and roll/management signals (params: `roll_delta`, `roll_dte`).
- **`earnings_calendar`** - next single-name earnings dates for your holdings (or a symbol list),
  sorted by proximity, with BMO/AMC session, days away, and within-window flag; ETFs/funds listed
  separately. Sourced from Robinhood earnings data (no extra API key).
- **`regime_classifier`** - one composite risk-on/constructive/neutral/caution/risk-off read folding
  VIX level + VIX term structure + NFCI + HY OAS + 2s10s curve + Sahm rule, with a 0DTE posture.
  42 tools total.

### Changed
- Robinhood option-position normalizer now also carries `avgPrice`, `mult`, and `mark` (enables the
  covered-call premium/extrinsic math).

## [0.5.0] - 2026-06-19

### Added
- **Discipline / anti-overtrading layer (3 tools).** `daily_pnl_curve` (realized-P&L curve from
  Robinhood fills with target-cross + give-back), `daily_review` (win rate, expectancy, profit factor,
  P&L by hour, before-vs-after-target split), and `should_i_trade` (real-time GO/CAUTION/STOP gate).
  Realized P&L is netted from `net_amount` (fees included) with FIFO open->close round-trip matching.
- **0DTE decision support (3 tools).** `expected_move` (ATM-straddle range + sigma levels),
  `strike_probabilities` (per-strike prob-ITM and prob-of-touch), and `daily_game_plan` (expected move
  + gamma flip/walls + max-pain + high-OI pins -> support/resistance). 39 tools total.

### Notes
- Discipline tools assume manual closes (the 0DTE scalping style); a recon note flags any expired or
  still-open positions where net cash flow diverges from round-trip realized P&L.
- Tunables: `TE_GIVEBACK_FRAC` (0.40), `TE_RAPID_REENTRY_SECS` (90), `TE_LATE_SESSION_ET` (15:45).

## [0.4.0] - 2026-06-19

### Added
- **E\*TRADE as a live aggregator source.** Auto-pulls E\*TRADE stock + option positions via the cached
  `pyetrade` OAuth session shared with the etrade MCP. New `etrade_positions` tool (33 tools total);
  toggle with `include_etrade`.
- **Editable beta map for SPX-weighting.** Auto-pulled equities are now beta-weighted using a built-in
  map (ICE, NVDA, SCHD, VOO, ...), overridable via `BETA_OVERRIDES` or `BETA_MAP_FILE`. `net_greeks` /
  `risk_summary` now report a meaningful `netDelta_betaWeighted$` distinct from raw delta.

### Notes
- Requires `pyetrade`. E\*TRADE access tokens expire nightly; re-authorize via the etrade MCP if the
  cached token is stale. E\*TRADE equity-option Greeks aren't fetched yet (SPX/SPXW priced via CBOE).

## [0.3.0] - 2026-06-19

### Added
- **Robinhood as a live aggregator source.** The risk/Greeks aggregator now auto-pulls Robinhood stock
  holdings (`build_holdings`) and option legs — with broker-provided delta/gamma/theta/vega/IV — via the
  cached `robin_stocks` session, alongside Alpaca. New `robinhood_positions` tool (32 tools total). Each
  source is toggleable per call (`include_alpaca` / `include_robinhood` / `include_file`).
- `_position_risk` now uses broker-supplied option Greeks when present (`greeksSource: "broker"`).

### Notes
- Requires `robin_stocks`; the session pickle (`~/.robinhood/`) is shared with the robinhood-local
  server and refreshes every 7 days (device-approval prompt on first use after expiry).

## [0.2.0] - 2026-06-19

Expanded from a Tier-1 options cockpit into a full trading-context server (31 tools).

### Added
- **Tier 2 — FRED macro (key-less):** `fed_funds`, `yield_curve`, `inflation`, `labor_market`,
  `growth`, `financial_conditions`, `recession_indicators`, `series`, `latest`, `series_search`,
  `fred_status`. Sourced from the FRED fredgraph CSV endpoint (no key); optional `FRED_API_KEY`
  enables catalog search.
- **Cross-broker risk / Greeks aggregator:** `net_greeks`, `risk_summary`, `concentration`,
  `scenario_shock`, `daily_target`, `alpaca_positions`, `load_positions`, `risk_status`. Aggregates
  live Alpaca positions with a broker-agnostic positions file; SPX/SPXW options priced off CBOE,
  equities beta-weighted. Includes a daily-target / post-target-overtrading discipline check.

### Notes
- FRED's CDN requires a plain User-Agent; the FRED client uses one (CBOE still uses a browser UA).

## [0.1.0] - 2026-06-19

Initial release. 12 tools across four modules, sourced from free, key-less data
(CBOE delayed quotes + TreasuryDirect), with an optional FMP/Finnhub key for a live
economic calendar.

### Added
- **Chain & Greeks:** `options_chain`, `option_quote`, `expirations`.
- **Dealer positioning:** `gamma_exposure` (GEX + zero-gamma flip), `gamma_walls`
  (call/put walls + max-pain), `zero_dte_exposure` (0DTE dashboard with pin & expected move),
  `dealer_exposure` (DEX / vanna / charm).
- **Vol complex:** `vix_complex`, `vix_term_structure`.
- **Event clock:** `economic_calendar` (rule-based + curated + live Treasury auctions),
  `next_event`.
- `traders_edge_status` health check.
- Vectorized Black–Scholes Greeks engine (numpy), ET-aware time-to-expiry, and offline test suite.
