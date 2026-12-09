#!/usr/bin/env bash
# (#10) One command to run the offline plumbing suite before restarting Claude Desktop.
# No network, no broker. Lives alongside test_traders_edge.py.
set -e
# Prefer the repo virtualenv, fall back to system python3.
if [ -z "$PY" ]; then
  if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
fi
F="${1:-traders_edge_mcp.py}"
echo "== --selftest ==";              "$PY" "$F" --selftest
echo "== freshness lint (#1) ==";     "$PY" test_freshness_lint.py "$F"
echo "== sqlite persistence (#3) =="; "$PY" test_sqlite_persistence.py "$F"
# Optional B1-B15 plumbing regression: only runs if that script is also present.
if [ -f test_b20_eod_date.py ] && [ -n "$TE_LIVE" ]; then
  echo "== B20 eod_wrap date =="; PYTHONPATH="$(pwd)" "$PY" test_b20_eod_date.py
fi

if [ -f test_spy_xsp.py ]; then
  echo "== SPY/XSP 0DTE map =="; PYTHONPATH="$(pwd)" "$PY" test_spy_xsp.py
fi

if [ -f test_b28_rh_session.py ]; then
  echo "== B28 shared RH session + SESSION_EXPIRED =="; PYTHONPATH="$(pwd)" "$PY" test_b28_rh_session.py 2>/dev/null
fi

if [ -f test_b27_cboe_down.py ]; then
  echo "== B27 CBOE-down fallbacks =="; PYTHONPATH="$(pwd)" "$PY" test_b27_cboe_down.py 2>/dev/null
fi

if [ -f test_b26_rh_challenge.py ]; then
  echo "== B26 RH challenge fail-fast =="; PYTHONPATH="$(pwd)" "$PY" test_b26_rh_challenge.py 2>/dev/null
fi

if [ -f test_b25_macro_regime.py ]; then
  echo "== B25 macroRegime rename =="; PYTHONPATH="$(pwd)" "$PY" test_b25_macro_regime.py
fi

if [ -f test_b24_morning_brief.py ]; then
  echo "== B24 morning_brief bounded =="; PYTHONPATH="$(pwd)" "$PY" test_b24_morning_brief.py
fi

if [ -f test_b23_prevclose.py ]; then
  echo "== B23 CBOE prev-close =="; PYTHONPATH="$(pwd)" "$PY" test_b23_prevclose.py
fi

if [ -f test_b21_b22.py ]; then
  echo "== B21/B22 spot+auth gate =="; PYTHONPATH="$(pwd)" "$PY" test_b21_b22.py
fi

if [ -f test_b17_b19_parity.py ]; then
  echo "== B17/B19 parity gate =="; PYTHONPATH="$(pwd)" "$PY" test_b17_b19_parity.py
fi

if [ -f regress_b1_b15.py ]; then
  echo "== plumbing regression ==";   "$PY" regress_b1_b15.py
else
  echo "== plumbing regression == (skipped: regress_b1_b15.py not in repo)"
fi
echo "ALL OFFLINE SUITES PASSED"
