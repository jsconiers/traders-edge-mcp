"""B27 offline probes: CBOE 403 must not blank the vol gauges or hide the RH chain."""
import asyncio, sys
import traders_edge_mcp as te

fails = []
def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond: fails.append(name)

async def boom(*a, **k):
    raise te.EdgeError("Bad response from https://cdn.cboe.com/...: Client error '403 Forbidden'")

te._get_json = boom
te._load_chain = boom
te._etrade_index_quote_sync = lambda syms: {
    "VIX": {"value": 23.69, "realtime": True}, "VIX9D": {"value": 26.06, "realtime": True},
    "VIX3M": {"value": 23.95, "realtime": True}, "VVIX": {"value": 108.16, "realtime": True}}
te._rh_index_quote_sync = lambda syms: {}

vts = asyncio.run(te.vix_term_structure())
vals = {c["index"]: c["value"] for c in vts["curve"]}
check("B27 VIX falls back to E*TRADE", vals.get("VIX") == 23.69)
check("B27 VIX1D honestly null when no feed carries it", vals.get("VIX1D") is None)
check("B27 regime computed from fallback", vts.get("regime") == "backwardation (stress)")
check("B27 asof names the fallback source", "etrade_market" in vts["asof"])
check("B27 CBOE negative-cached after 403", te._cboe_quote_down["until"] > 0)

async def rh_ok(expiry):
    return {"spot": 7214.0, "options": [{"x": 1}] * 400, "asof": None,
            "source": "robinhood_live", "freshness": {"parityCheck": "ok", "paritySpot": 7214.0}}
async def passthru(ch): return ch
async def live(): return 7213.96, "etrade_market"
te._rh_chain_cached = rh_ok
te._verify_parity_spot = passthru
te._live_spx_print = live
te._spy_live_sync = lambda: 720.25
fh = asyncio.run(te.feed_health())
check("B27 feed_health no longer returns early on CBOE 403", "rhChain" in fh)
check("B27 cboeChain feed marked DOWN", fh["feeds"]["cboeChain"]["verdict"] == "DOWN")
check("B27 composite OK on RH chain + live print", fh["compositeVerdict"] == "OK")
st = asyncio.run(te.traders_edge_status())
check("B27 status reports RH fallback", (st.get("fallback") or {}).get("source") == "robinhood_live")

if fails:
    print("\nB27 FAILED: " + ", ".join(fails)); sys.exit(1)
print("\nALL B27 PROBES PASSED")
