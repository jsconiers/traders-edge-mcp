"""B28: one shared Robinhood session, and an expired login reported as SESSION_EXPIRED.

Offline: robin_stocks login, profile and HTTP are stubbed; no credentials or network are used.
Caught live 2026-12-09: with a 7-day-old login, feed_health said NO_TODAY_EXPIRY, spy_xsp_zero_dte
said "chain too thin (iv:0 oi:0)" and rolled onto tomorrow, and morning_brief returned null levels
with no reason. After rh_reauth.py rewrote the shared pickle, the server kept its old token.
"""
import asyncio, os, sys, builtins
os.environ["RH_ENV_FILE"] = "/nonexistent/.env"
os.environ["RH_USERNAME"], os.environ["RH_PASSWORD"] = "test-user", "test-pass"
import traders_edge_mcp as T
import robin_stocks.robinhood as rh
import robin_stocks.robinhood.helper as H

builtins.input = lambda *a, **k: (_ for _ in ()).throw(AssertionError("input() inside the server"))
fails = []
def ck(n, c):
    print(("ok   " if c else "FAIL ") + n)
    if not c: fails.append(n)

def raw(name):
    f = getattr(T, name)
    return getattr(f, "fn", None) or getattr(f, "__wrapped__", None) or f

mtime = {"v": 1000.0}
T._rh_pickle_mtime = lambda: mtime["v"]
logins = {"n": 0}
def fake_login(*a, **k): logins["n"] += 1
rh.login = fake_login
profile = {"ok": True}
rh.load_account_profile = lambda *a, **k: ({"account_number": "x"} if profile["ok"] else None)

def reset():
    T._rh_logged_in = False; T._rh_block["pickle_mtime"] = None; T._rh_login_mtime["v"] = None
    T._rh_auth_state.update(expired=False, since=None, error=None, checked=0.0, ok=None)
    logins["n"] = 0; T._cache.clear()

# 1. Shared pickle: a refreshed session file is adopted without a restart
reset(); T._rh_login_sync()
ck("B28 first call logs in", logins["n"] == 1 and T._rh_logged_in)
T._rh_login_sync()
ck("B28 unchanged pickle -> no second login", logins["n"] == 1)
mtime["v"] = 2000.0      # rh_reauth.py or robinhood-local rewrote ~/.robinhood/robinhood.pickle
T._rh_login_sync()
ck("B28 changed pickle -> reloads the shared session", logins["n"] == 2)
ck("B28 records the adopted pickle", T._rh_login_mtime["v"] == 2000.0)

# 2. Session probe distinguishes "logged out" from "nothing listed"
reset(); profile["ok"] = True
try: T._rh_check_session("test"); r = None
except T.EdgeError as e: r = str(e)
ck("B28 live session -> check passes silently", r is None and not T._rh_auth_state["expired"])
reset(); profile["ok"] = False; T._rh_logged_in = True
try: T._rh_check_session("no SPXW instruments"); r = None
except T.EdgeError as e: r = str(e)
ck("B28 dead session -> SESSION_EXPIRED", r is not None and "SESSION_EXPIRED" in r)
ck("B28 error carries the re-auth command", r is not None and "rh_reauth.py" in r)
ck("B28 hint says the login is shared", "robinhood-local" in T.RH_REAUTH_HINT)
ck("B28 dead session drops the latched login", T._rh_logged_in is False)
ck("B28 auth state remembered", T._rh_auth_state["expired"] and T._rh_auth_state["since"])

# 3. The SPXW chain: empty answers under a dead login name the login, not the market
reset(); profile["ok"] = False
T._rh_chain_id_cache.update(id="cid", ts=10**12)
H.request_get = lambda *a, **k: None          # what robin_stocks returns on a 401
try: T._rh_chain_sync("2026-12-09"); r = None
except T.EdgeError as e: r = str(e)
ck("B28 SPXW: no instruments + dead login -> SESSION_EXPIRED", r and "SESSION_EXPIRED" in r)
reset(); profile["ok"] = True
try: T._rh_chain_sync("2026-12-09"); r = None
except T.EdgeError as e: r = str(e)
ck("B28 SPXW: no instruments + live login -> plain 'no instruments'",
   r and "no SPXW instruments" in r and "SESSION_EXPIRED" not in r)
reset(); profile["ok"] = False
H.request_get = lambda *a, **k: [None]        # the other 401 shape
T._rh_chain_id_cache.update(id=None, ts=0)
try: T._rh_chain_sync("2026-12-09"); r = None
except T.EdgeError as e: r = str(e)
except AttributeError as e: r = "AttributeError " + str(e)
ck("B28 [None] probe no longer null-derefs", r and "AttributeError" not in r and "SESSION_EXPIRED" in r)

# 4. _rh_chain_cached swallows to None but remembers why; feed_health can then say so
reset(); profile["ok"] = False; T._rh_chain_id_cache.update(id="cid", ts=10**12)
H.request_get = lambda *a, **k: None
got = asyncio.run(T._rh_chain_cached("2026-12-09"))
ck("B28 cached chain returns None on a dead login", got is None)
ck("B28 ...and records SESSION_EXPIRED for feed_health", T._rh_auth_state["expired"])

# 5. spy_xsp_zero_dte asks for TODAY before trusting RH's expiry list
TODAY = T._today_et().isoformat()
reset(); profile["ok"] = True
asked = []
def fake_mini(sym, expiry):
    asked.append(expiry)
    raise T.EdgeError(f"RH returned no {sym} instruments for {expiry}")
T._mini_chain_sync = fake_mini
T._mini_expiries_sync = lambda sym: ["2099-01-02"]     # a list that omits today
T._etrade_index_quote_sync = lambda s: {}
async def fake_z(): return {"error": "down"}
T.zero_dte_exposure = fake_z
r = asyncio.run(raw("spy_xsp_zero_dte")(symbol="SPY"))
ck("B28 spy_xsp tries today first", asked and asked[0] == TODAY)
ck("B28 ...then falls back to the listed expiry", r.get("expiration") == "2099-01-02")
reset()
def dead_mini(sym, expiry):
    raise T.EdgeError("Robinhood SESSION_EXPIRED (test). " + T.RH_REAUTH_HINT)
T._mini_chain_sync = dead_mini
r = asyncio.run(raw("spy_xsp_zero_dte")(symbol="SPY"))
ck("B28 spy_xsp: dead login -> error + action, not 'too thin'",
   "SESSION_EXPIRED" in r.get("error", "") and "rh_reauth.py" in r.get("action", ""))
ck("B28 spy_xsp: dead login does not roll to another expiry", "expiration" not in r)

if fails:
    print("B28 TESTS FAILED: " + ", ".join(fails)); sys.exit(1)
print("ALL B28 PROBES PASSED")
