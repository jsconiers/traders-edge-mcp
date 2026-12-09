"""Offline tests for spy_xsp_zero_dte (2026-12-05): stubbed broker, no network, no orders.
Run: PYTHONPATH="$(pwd)" .venv/bin/python test_spy_xsp.py"""
import asyncio
import datetime as dt
import math

import traders_edge_mcp as T


def raw(n):
    f = getattr(T, n)
    return getattr(f, "fn", getattr(f, "__wrapped__", f))


fails = []


def ck(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


EXP = (T._today_et() + dt.timedelta(days=3)).isoformat()   # a few days out keeps the gamma math finite


def chain(sym, spot, call_heavy, put_heavy, base=1000, heavy=20000):
    """A clean synthetic chain: marks obey put-call parity exactly, IV flat, OI piled on two strikes."""
    rows = []
    for k in range(int(spot) - 25, int(spot) + 26):
        for cp in ("C", "P"):
            intrinsic = max(0.0, (spot - k) if cp == "C" else (k - spot))
            mid = round(intrinsic + 2.0 * math.exp(-((k - spot) ** 2) / 200.0) + 0.05, 4)
            oi = heavy if (cp == "C" and k == call_heavy) or (cp == "P" and k == put_heavy) else base
            rows.append({"symbol": f"{sym}{k}{cp}", "rhId": f"{k}{cp}", "root": sym, "expiry": EXP,
                         "cp": cp, "strike": float(k), "bid": mid, "ask": mid, "mid": mid, "iv": 0.18,
                         "oi": float(oi), "volume": 0.0, "last": mid, "delta": 0.0, "gamma": 0.0})
    return rows


SPX_Z = {"spot": 7290.0, "expiration": EXP, "regime": "short gamma (trend / amplify)",
         "gammaFlip": 7335.5, "callWall": {"strike": 7300.0, "gamma_$mm": 1.0},
         "putWall": {"strike": 7200.0, "gamma_$mm": 1.0}, "maxPainPin": 7390.0,
         "expectedMove": {"expectedMovePts": 71.7}}


def stub(sym_chain=None, quotes=None, z=None, chain_error=None, expiries=None):
    T._cache.clear()
    exp_list = list(expiries if expiries is not None else [EXP])
    T._mini_expiries_sync = lambda sym: list(exp_list)

    def fake_chain(sym, expiry):
        if chain_error:
            raise T.EdgeError(chain_error)
        if expiry not in exp_list:   # B28: like RH, no contracts for an unlisted date
            raise T.EdgeError(f"RH returned no {sym} instruments for {expiry}")
        opts = sym_chain
        return {"spot": T._parity_spot(opts), "options": opts, "source": "test", "freshness": {},
                "asof": "test"}
    T._mini_chain_sync = fake_chain
    T._etrade_index_quote_sync = lambda s: dict(quotes or {})

    async def fake_z():
        return dict(z if z is not None else SPX_Z)
    T.zero_dte_exposure = fake_z


run = lambda **kw: asyncio.run(raw("spy_xsp_zero_dte")(**kw))

# ---- pure helpers
ck("parity spot recovers spot", abs(T._parity_spot(chain("SPY", 728.0, 735, 725)) - 728.0) < 1e-9)
ck("parity spot of nothing is 0", T._parity_spot([]) == 0.0)
md = [{"instrument": "https://api.robinhood.com/options/instruments/id1/", "bid_price": "1.00",
       "ask_price": "1.10", "mark_price": "1.05", "implied_volatility": "0.2", "open_interest": 5,
       "volume": 7, "last_trade_price": "1.04", "delta": "0.4", "gamma": "0.05"},
      {"instrument": "https://api.robinhood.com/options/instruments/nope/", "bid_price": "9"},
      {"instrument": "https://api.robinhood.com/options/instruments/id2/", "bid_price": None,
       "ask_price": None, "mark_price": "0.50", "implied_volatility": None, "open_interest": None}]
byid = {"id1": {"id": "id1", "type": "call", "strike_price": "730.0000"},
        "id2": {"id": "id2", "type": "put", "strike_price": "725.0000"}}
rows = T._mini_normalize("SPY", "2026-12-07", byid, md)
ck("normalize keeps known instruments only", [r["rhId"] for r in rows] == ["id1", "id2"])
ck("normalize builds the OCC symbol", rows[0]["symbol"] == "SPY261207C00730000")
ck("normalize mid, iv, oi", rows[0]["mid"] == 1.05 and rows[0]["iv"] == 0.2 and rows[0]["oi"] == 5.0)
ck("normalize falls back to the mark, nulls to 0", rows[1]["mid"] == 0.5 and rows[1]["iv"] == 0.0
   and rows[1]["oi"] == 0.0 and rows[1]["cp"] == "P")
sm = T._spx_in_terms(SPX_Z, 10.0)
ck("spxMap divides every level", (sm["spot"], sm["gammaFlip"], sm["callWall"], sm["putWall"],
                                   sm["maxPainPin"], sm["expectedMovePts"])
   == (729.0, 733.55, 730.0, 720.0, 739.0, 7.17))
same = {"SPX": {"value": 7297.07, "quoteStatus": "CLOSING"}, "SPY": {"value": 728.08, "quoteStatus": "CLOSING"}}
mixed = {"SPX": {"value": 7297.07, "quoteStatus": "CLOSING"}, "SPY": {"value": 723.27, "quoteStatus": "EH_REALTIME"}}
ck("print ratio when both prints share a status", T._mini_print_check("SPY", same)["ratio"] == round(7297.07 / 728.08, 4))
ck("no print ratio across statuses", T._mini_print_check("SPY", mixed)["ratio"] is None)
ck("no print check without both prints", T._mini_print_check("SPY", {"SPX": {"value": 1.0}}) is None)

# ---- the tool, SPY
stub(sym_chain=chain("SPY", 728.0, 735, 725), quotes=same)
r = run(symbol="SPY")
ck("SPY: own call wall at the heavy call strike", (r.get("callWall") or {}).get("strike") == 735.0)
ck("SPY: own put wall at the heavy put strike", (r.get("putWall") or {}).get("strike") == 725.0)
ck("SPY: spot from parity", r.get("spot") == 728.0)
ck("SPY: expected move present", (r.get("expectedMove") or {}).get("atmStrike") == 728.0)
ck("SPY: ratio from same-status prints", r["spxMap"]["ratio"] == round(7297.07 / 728.08, 4)
   and r["spxMap"]["ratioSource"].startswith("E*TRADE"))
ck("SPY: nearest-expiry note when nothing expires today", "nearest expiry" in r.get("note", ""))
ck("SPY: a deep book gets no thin note", "thin" not in r.get("note", ""))
stub(sym_chain=chain("SPY", 728.0, 735, 725), quotes=mixed)
r = run(symbol="spy")
ck("SPY: parity ratio when prints disagree in status", r["spxMap"]["ratio"] == round(7290.0 / 728.0, 4)
   and "parity" in r["spxMap"]["ratioSource"])
stub(sym_chain=None, quotes=same, chain_error="RH SPY chain too thin")
r = run(symbol="SPY")
ck("SPY: own-book failure is reported", "too thin" in r.get("ownBookError", ""))
ck("SPY: spxMap still comes from the prints", r.get("spxMap", {}).get("ratio") == round(7297.07 / 728.08, 4))
stub(sym_chain=None, quotes={}, chain_error="down")
r = run(symbol="SPY")
ck("SPY: no own spot and no prints -> spxMapError", "spxMapError" in r and "spxMap" not in r)

# ---- the tool, XSP
stub(sym_chain=chain("XSP", 729.0, 735, 725, base=10, heavy=400), quotes={})
r = run(symbol="XSP", expiration=EXP)
ck("XSP: ratio is exactly 10", r["spxMap"]["ratio"] == 10.0 and "definition" in r["spxMap"]["ratioSource"])
ck("XSP: spot vs SPX/10", r["spxMap"]["xspSpotMinusSpxOver10"] == 0.0)
ck("XSP: thin book noted", "thin" in r.get("note", ""))
ck("XSP: explicit expiration skips the nearest-expiry lookup", "nearest expiry" not in r.get("note", ""))
stub(sym_chain=None, chain_error="down")
r = run(symbol="XSP", expiration=EXP)
ck("XSP: spxMap even without its own book", r.get("spxMap", {}).get("callWall") == 730.0)

# ---- zero_dte_exposure names today's expiry "today" (caught live 2026-12-08)
TODAY = T._today_et().isoformat()
stub(sym_chain=chain("SPY", 728.0, 735, 725), quotes=same, z={**SPX_Z, "expiration": "today"},
     expiries=[TODAY])
r = run(symbol="SPY", expiration=TODAY)
ck("'today' reads as today's date", r["spxMap"]["spxExpiration"] == TODAY)
ck("no false book-mismatch note", "spxMap is the SPX" not in r.get("note", ""))

# ---- guards
ck("rejects other symbols", "error" in run(symbol="QQQ"))
stub(sym_chain=chain("SPY", 728.0, 735, 725), expiries=["2001-01-02"])
ck("no upcoming expiry -> error", "no SPY expirations" in run(symbol="SPY").get("error", ""))
stub(sym_chain=chain("SPY", 728.0, 735, 725), z={"error": "chain down"})
r = run(symbol="SPY", expiration=EXP)
ck("SPX map failure is reported, own book still returned", r.get("spxMapError") == "chain down"
   and (r.get("callWall") or {}).get("strike") == 735.0)

print("SPY/XSP 0DTE MAP TESTS " + ("FAILED: " + ", ".join(fails) if fails else "PASSED"))
raise SystemExit(1 if fails else 0)
