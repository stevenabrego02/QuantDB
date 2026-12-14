"""Build the HTML report for the holding-period study from its JSON results.

    python -m quantdb.research.report --results results/ --out report.html

Expects ``<results>/res_<SYMBOL>_A.json`` (choose on 2017-21, test on 2022-26) and
``res_<SYMBOL>_B.json`` (choose on 2022-26, test on 2017-21) for SPY and QQQ.
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

HORIZONS = [("intraday", "Intraday (0DTE)"), ("multi_day", "Multi-day (1-5 days)"),
            ("multi_week", "Multi-week (2-3 weeks)"), ("monthly", "Monthly (~1 month)")]
SIG = {"always_call": "Buy calls", "always_put": "Buy puts", "trend": "Trend (50-day)",
       "mean_reversion": "Mean reversion (RSI-2)", "straddle": "Straddle", "straddle_cheap_vol": "Straddle when IV < realized"}


def pct(x, d=1, sign=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x*100:+.{d}f}%" if sign else f"{x*100:.{d}f}%"


def usd(x, d=0):
    return ("-" if x < 0 else "") + f"${abs(x):,.{d}f}"


def describe(cfg):
    sig = SIG.get(cfg["signal"], cfg["signal"])
    leg = "ATM" if cfg["signal"].startswith("straddle") else f"{int(cfg['delta']*100)}-delta"
    exp = "same-day expiry" if cfg["dte"] == 0 else f"{cfg['dte']}-day expiry"
    hold = "buy at open, sell by close" if cfg["hold"] == 0 else f"hold up to {cfg['hold']} trading day{'s' if cfg['hold'] > 1 else ''}"
    ex = []
    if cfg.get("take_profit"):
        ex.append(f"take profit +{int(cfg['take_profit']*100)}%")
    if cfg.get("stop"):
        ex.append(f"stop {int(cfg['stop']*100)}%")
    return f"{sig}, {leg}, {exp}, {hold}" + (f", {' / '.join(ex)}" if ex else "")


def verdict(a, b):
    """Plain verdict from the two folds."""
    oa, ob = a["oos"], b["oos"]
    if not oa.get("n") or not ob.get("n"):
        return "no", "Not enough trades"
    lo_a, lo_b = oa["mean_ret_ci95"][0], ob["mean_ret_ci95"][0]
    s10a = a["sensitivity"]["entry_10pct_over_model"]["mean_ret"]
    s10b = b["sensitivity"]["entry_10pct_over_model"]["mean_ret"]
    if oa["mean_ret"] <= 0 or ob["mean_ret"] <= 0:
        return "no", "Negative expected value out of sample"
    if lo_a > 0 and lo_b > 0 and s10a > 0 and s10b > 0:
        return "yes", "Positive in both test periods, survives the price stress"
    if lo_a > 0 or lo_b > 0:
        return "maybe", "Positive, but not proven in both test periods or not past the price stress"
    return "maybe", "Positive on average, but the 95% interval includes zero"


def bars(items, lo=-1.0, hi=1.0):
    """items: [(label, value)] -> horizontal diverging bars, value as fraction."""
    rng = max(abs(lo), abs(hi))
    rows = []
    for lab, v in items:
        w = min(abs(v) / rng * 50, 50)
        side = f"left:50%;width:{w:.1f}%" if v >= 0 else f"left:{50-w:.1f}%;width:{w:.1f}%"
        cls = "pos" if v >= 0 else "neg"
        rows.append(f'<div class="br"><span class="bl">{html.escape(lab)}</span><span class="bt"><i class="{cls}" style="{side}"></i>'
                    f'<b class="mid"></b></span><span class="bv">{pct(v, 0)}</span></div>')
    return "".join(rows)


def hist(h):
    mx = max(h) or 1
    cols = "".join(f'<i style="height:{v/mx*100:.1f}%" class="{"neg" if k < 10 else "pos"}" title="{v}"></i>' for k, v in enumerate(h))
    return f'<div class="hist">{cols}</div><div class="hx"><span>-100%</span><span>0</span><span>+100%</span><span>+200%</span><span>+300% or more</span></div>'


def curve(points, w=640, h=160):
    if len(points) < 2:
        return ""
    ys = [p[1] for p in points]
    lo, hi = min(ys + [5000]), max(ys + [5000])
    span = hi - lo or 1
    pts = " ".join(f"{i/(len(ys)-1)*w:.1f},{h-(y-lo)/span*h:.1f}" for i, y in enumerate(ys))
    base = h - (5000 - lo) / span * h
    return (f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" class="curve"><line x1="0" x2="{w}" y1="{base:.1f}" y2="{base:.1f}" class="base"/>'
            f'<polyline points="{pts}"/></svg><div class="hx"><span>{points[0][0][:7]}</span><span>start $5,000 (dashed)</span>'
            f'<span>{points[-1][0][:7]}: {usd(ys[-1])}</span></div>')


def build(results: Path) -> str:
    R = {s: {f: json.loads((results / f"res_{s}_{f}.json").read_text()) for f in "AB"} for s in ("SPY", "QQQ")}
    meta = R["SPY"]["A"]["meta"]
    spy_now = meta["spy_now"]

    # ---------------------------------------------------------------- summary cards (SPY)
    cards = []
    for h, name in HORIZONS:
        a, b = R["SPY"]["A"]["best"][h], R["SPY"]["B"]["best"][h]
        v, why = verdict(a, b)
        cards.append(f'''<div class="card {v}"><h3>{name}</h3>
<p class="big">{pct(a["oos"]["mean_ret"])} <small>/ {pct(b["oos"]["mean_ret"])}</small></p>
<p class="cap">Average return per trade on premium, net of fees and spread: tested on 2022-26 / on 2017-21</p>
<p class="tag">{dict(yes="Positive and robust", maybe="Positive but unproven", no="No edge")[v]}</p><p class="why">{why}</p></div>''')

    # ---------------------------------------------------------------- results tables
    def table(sym):
        rows = []
        for h, name in HORIZONS:
            for f, per in (("A", "2022-26"), ("B", "2017-21")):
                b = R[sym][f]["best"][h]
                o = b["oos"]
                if not o.get("n"):
                    continue
                sz = b["sizing"]
                s = b["sensitivity"]
                rows.append(f'''<tr><td>{name}</td><td>{per}</td><td>{html.escape(describe(b["config"]))}</td><td>{o["n"]} ({o["trades_per_year"]:.0f}/yr)</td>
<td>{pct(o["win_rate"],0,False)}</td><td>{pct(o["avg_win"],0)}</td><td>{pct(o["avg_loss"],0)}</td><td class="ev">{pct(o["mean_ret"])}</td>
<td>{pct(o["mean_ret_ci95"][0],0)} to {pct(o["mean_ret_ci95"][1],0)}</td><td>{usd(sz["unit_cost"])}</td><td>{usd(o["mean_ret"]*sz["unit_cost"])}</td>
<td>{pct(s["entry_5pct_over_model"]["mean_ret"],0)} / {pct(s["entry_10pct_over_model"]["mean_ret"],0)}</td></tr>''')
        return f'''<div class="scroll"><table><thead><tr><th>Horizon</th><th>Test years</th><th>Rule chosen on the other years</th><th>Trades</th><th>Win rate</th><th>Avg win</th><th>Avg loss</th>
<th>EV per trade</th><th>95% interval</th><th>Cost of 1 contract</th><th>EV $ per contract</th><th>EV if entry 5% / 10% dearer</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'''

    # ---------------------------------------------------------------- sizing section (SPY, test 2022-26 and 2017-21)
    def sizing_block(sym, h, f):
        b = R[sym][f]["best"][h]
        if not b["oos"].get("n"):
            return ""
        sz, o = b["sizing"], b["oos"]
        p, W, L = o["win_rate"], o["avg_win"], -o["avg_loss"]
        k_simple = (p / L - (1 - p) / W) if W > 0 and L > 0 else 0
        sim = b["sims"]["one_min"]
        hk = sz["half_kelly_fraction"]
        rec = sz["recommended_fraction"]
        one = sz["min_fraction_for_one_contract"]
        g = sz["half_kelly"]["growth_per_trade"]
        return f'''<div class="panel"><h3>{dict(HORIZONS)[h]}, {sym}, tested on {"2022-26" if f == "A" else "2017-21"}</h3>
<ol class="math">
<li>Per trade you risk the premium. Return r on premium: win rate p = {pct(p,0,False)}, average win W = {pct(W,0)}, average loss L = {pct(-L,0)}.</li>
<li>Expected value per trade: E[r] = p·W - (1-p)·L = {pct(o["mean_ret"])} of premium (95% interval {pct(o["mean_ret_ci95"][0],0)} to {pct(o["mean_ret_ci95"][1],0)}; bootstrap probability that the true mean is above zero: {pct(sz["p_mean_positive"],0,False)}).</li>
<li>Kelly fraction of equity to spend on premium, two-outcome formula f* = p/L - (1-p)/W = {pct(max(k_simple,0),1,False)}; on the full distribution, f* = argmax E[ln(1+f·r)] = {pct(sz["kelly"],1,False)}.</li>
<li>Estimation risk: re-estimating Kelly on 400 resamples of the trades gives a middle half of {pct(sz["kelly_boot_p25"],1,False)} to {pct(sz["kelly_boot_p75"],1,False)}. Half-Kelly = {pct(hk,1,False)}; the rule min(half-Kelly, 25th percentile) gives {pct(rec,1,False) if sz["edge_proven"] else "0% (edge not proven: paper trade first)"}.</li>
<li>One contract costs about {usd(sz["unit_cost"])} at today's {sym} price, which is {pct(one,1,False)} of $5,000. {"So at $5K the smallest possible trade is already above the Kelly-based size." if one > max(rec, hk) else "So $5K can buy " + str(sz["half_kelly"]["contracts_at_5k"]) + " contract(s) at half-Kelly."}</li>
<li>Max loss per trade at one contract: {usd(sz["unit_cost"])}. Expected dollar value per trade at one contract: {usd(o["mean_ret"]*sz["unit_cost"])}. Growth per trade at half-Kelly g = E[ln(1+f·r)] = {g*100:.3f}%, about {o["trades_per_year"]:.0f} trades a year, median compounding {pct(math.exp(g*o["trades_per_year"])-1 if hk else 0,0)} a year if the edge is real.</li>
</ol>
<p class="sim">One year of trades, 5,000 simulated paths drawn from these trades, starting at $5,000, at least one contract while it costs no more than 15% of the account: median ending {usd(sim["median_end"])}, 5th to 95th percentile {usd(sim["p5_end"])} to {usd(sim["p95_end"])}, chance of ending below $5,000 {pct(sim["p_loss"],0,False)}, chance of a 50% drawdown on the way {pct(sim["p_dd50"],0,False)}, trades skipped because the account was too small {pct(sim["skipped_share"],0,False)}.</p>
{curve(b["history"]["one_min"]["curve"])}
<p class="cap">The actual sequence of tested trades, same sizing rule: max drawdown {pct(b["history"]["one_min"]["max_drawdown"],0,False)}.</p></div>'''

    # ---------------------------------------------------------------- robustness
    def years(sym, h):
        items = []
        for f in "BA":
            items += [(y, v["mean_ret"]) for y, v in R[sym][f]["best"][h].get("per_year", {}).items()]
        return bars(sorted(items), -1, 1)

    sens_rows = []
    for h, name in HORIZONS:
        for f, per in (("A", "2022-26"), ("B", "2017-21")):
            b = R["SPY"][f]["best"][h]
            if not b["oos"].get("n"):
                continue
            s = b["sensitivity"]
            sens_rows.append(f"<tr><td>{name}</td><td>{per}</td><td>{pct(b['oos']['mean_ret'])}</td><td>{pct(s['fill_half_spread']['mean_ret'])}</td>"
                             f"<td>{pct(s['iv_plus_5pct']['mean_ret'])}</td><td>{pct(s['entry_5pct_over_model']['mean_ret'])}</td><td>{pct(s['entry_10pct_over_model']['mean_ret'])}</td>"
                             f"<td>{b['n_configs_tested']}</td><td>{pct(b['share_positive_oos'],0,False)}</td></tr>")

    # direction check: same contract, calls vs puts, on the test years
    dir_rows = []
    for h, name in HORIZONS:
        for f, per in (("A", "2022-26"), ("B", "2017-21")):
            al = R["SPY"][f]["all"]
            key = {"intraday": "0d|hold0", "multi_day": "7d|hold3", "multi_week": "30d|hold10", "monthly": "45d|hold21"}[h]
            c = al.get(f"{h}|always_call|{key}|d0.3|notp|nosl", {}).get("oos", {})
            p = al.get(f"{h}|always_put|{key}|d0.3|notp|nosl", {}).get("oos", {})
            st = al.get(f"{h}|straddle|{key}|d0.5|notp|nosl", {}).get("oos", {})
            dir_rows.append(f"<tr><td>{name}</td><td>{per}</td><td>{pct(c.get('mean_ret'))}</td><td>{pct(p.get('mean_ret'))}</td><td>{pct(st.get('mean_ret'))}</td></tr>")

    hist_block = ""
    for h in ("multi_day", "monthly"):
        b = R["SPY"]["A"]["best"][h]
        if b["oos"].get("n"):
            pc = b["oos"]["pctl"]
            hist_block += (f'<div class="panel"><h3>{dict(HORIZONS)[h]}: return per trade, SPY, 2022-26</h3>{hist(b["oos"]["hist"])}'
                           f'<p class="cap">Percentiles: 5th {pct(pc["5"],0)}, 25th {pct(pc["25"],0)}, median {pct(pc["50"],0)}, 75th {pct(pc["75"],0)}, 95th {pct(pc["95"],0)}. '
                           f'Most trades lose; a minority of large winners carries the average.</p></div>')

    a = meta["assumptions"]
    return TEMPLATE.format(
        cards="".join(cards), spy_table=table("SPY"), qqq_table=table("QQQ"),
        sizing="".join(sizing_block("SPY", h, f) for h in ("multi_day", "multi_week", "monthly") for f in "AB"),
        years="".join(f'<div class="panel"><h3>{name}</h3>{years("SPY", h)}</div>' for h, name in HORIZONS),
        sens="".join(sens_rows), dirs="".join(dir_rows), hists=hist_block,
        spy_now=f"{spy_now:,.2f}", data_end=meta["data_end"], ratio=a["atm_vix_ratio"], skew=a["skew"],
    )


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Expected value by holding period</title>
<meta name="claude:search" content="A quant research report on buying SPY and QQQ options with a $5,000 account. It compares intraday, multi-day, multi-week and monthly holds by expected value per trade, win rate, confidence intervals, Kelly position sizing and risk of ruin, tested out of sample. Dark blue title band, white panels, diverging bar charts and tables.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Red+Hat+Display:wght@500;700&family=Red+Hat+Text:wght@400;500;700&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#eef1f7,#070f26);--panel:light-dark(#fff,#0f1b3d);--ink:light-dark(#0b1f4b,#e8ecf6);--mute:light-dark(#4a5878,#a9b4cf);--band:#0b1f4b;--acc:#e0115f;--pos:light-dark(#0b7a5a,#4fd1a5);--neg:light-dark(#b8324f,#ff7c97);--line:light-dark(#d9dfeb,#24305a)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Red Hat Text",system-ui,sans-serif;overflow-x:clip}}
h1,h2,h3{{font-family:"Red Hat Display",system-ui,sans-serif;line-height:1.1;margin:0 0 .5em}}
h1{{font-size:clamp(30px,4.6vw,48px);font-weight:700}}h2{{font-size:clamp(24px,3vw,32px);margin-top:1.6em}}h3{{font-size:19px}}
header{{background:var(--band);color:#fff;padding:40px 16px 36px}}header p{{color:#c9d3ec;max-width:70ch}}
.w{{max-width:1240px;margin:0 auto;padding:0 16px}}
.lead{{font-size:18px}}.lead b{{color:#fff}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin-top:26px}}
.card{{background:#fff;color:#0b1f4b;border-radius:10px;padding:18px}}
.card h3{{font-size:16px;color:#4a5878}}header .card p{{color:#0b1f4b}}header .card .cap,header .card .why{{color:#4a5878}}header .card .tag{{color:#fff}}.big{{font:700 34px/1 "Red Hat Display",sans-serif;margin:.2em 0}}.big small{{font-size:20px;color:#4a5878}}
.card.yes .tag{{background:#0b7a5a}}.card.maybe .tag{{background:#a86400}}.card.no .tag{{background:#e0115f}}
.tag{{display:inline-block;color:#fff;border-radius:999px;padding:2px 10px;font-size:13px;font-weight:700;margin:.4em 0 0}}
.cap,.why{{font-size:13px;color:var(--mute);margin:.3em 0}}.card .cap,.card .why{{color:#4a5878}}
nav{{position:sticky;top:0;background:var(--panel);border-bottom:1px solid var(--line);z-index:2}}nav .scroll{{display:flex;gap:18px;padding:10px 16px;max-width:1240px;margin:0 auto}}
nav a{{color:var(--ink);text-decoration:none;font-weight:500;white-space:nowrap;font-size:15px}}
@media(max-width:900px){{nav{{position:static}}}}
.panel{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:18px;margin:14px 0}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}}
.callout{{border-left:4px solid var(--acc);background:var(--panel);padding:16px 18px;border-radius:6px;margin:16px 0}}
table{{border-collapse:collapse;width:100%;font-size:14px;background:var(--panel)}}th,td{{text-align:left;padding:8px;border-bottom:1px solid var(--line);vertical-align:top}}th{{font-weight:700;font-size:13px}}
td.ev{{font-weight:700;color:var(--acc)}}
pre,.scroll{{overflow-x:auto}}
.br{{display:grid;grid-template-columns:4.5em 1fr 4.5em;gap:8px;align-items:center;font-size:14px;margin:3px 0}}
.bt{{position:relative;height:16px;background:light-dark(#f2f4f9,#16224a);border-radius:3px}}.bt i{{position:absolute;top:0;bottom:0;border-radius:3px}}.bt .mid{{position:absolute;left:50%;top:-2px;bottom:-2px;border-left:1px solid var(--mute)}}
i.pos{{background:var(--pos)}}i.neg{{background:var(--neg)}}.bv{{text-align:right;font-variant-numeric:tabular-nums}}
.hist{{display:flex;align-items:flex-end;gap:2px;height:140px;border-bottom:1px solid var(--line)}}.hist i{{flex:1;min-height:1px;border-radius:2px 2px 0 0}}
.hx{{display:flex;justify-content:space-between;font-size:13px;color:var(--mute);gap:8px;flex-wrap:wrap}}
.curve{{width:100%;height:160px;margin-top:10px}}.curve polyline{{fill:none;stroke:var(--acc);stroke-width:2;vector-effect:non-scaling-stroke}}.curve .base{{stroke:var(--mute);stroke-dasharray:4 4;vector-effect:non-scaling-stroke}}
.math li{{margin:.35em 0}}.sim{{font-size:15px}}
footer{{background:var(--band);color:#c9d3ec;padding:28px 16px;margin-top:40px;font-size:14px}}
@media(max-width:600px){{table{{font-size:13px}}}}
</style></head><body>
<header><div class="w">
<h1>Buying calls for a few days to a month had positive expected value; buying puts and same-day options did not</h1>
<p class="lead">SPY and QQQ long options, a $5,000 Schwab account, real 2017-2026 prices. In SPY, 30-delta calls held 1 day to 1 month averaged roughly +10% to +40% of the premium per trade after fees and spread. That edge comes from one source, the market's upward drift bought with leverage, and the confidence intervals are wide. <b>Paper trade it before risking money, and expect most individual trades to lose.</b></p>
<div class="cards">{cards}</div>
<p class="cap" style="color:#c9d3ec">Each rule was chosen on one half of the data and scored on the other half, both ways. SPY shown; QQQ in the tables.</p>
</div></header>
<nav><div class="scroll"><a href="#answer">Answer</a><a href="#results">Results</a><a href="#sizing">Position size math</a><a href="#robust">Robustness</a><a href="#rules">Account rules</a><a href="#method">Method and data</a></div></nav>
<main class="w">
<section id="answer"><h2>What this means for a $5,000 account</h2>
<div class="callout"><p><b>Same-day (0DTE) options:</b> no edge for SPY after the spread and fees, in either test period. Buying puts lost money at every horizon, in both test periods. Straddles roughly broke even or lost. The volatility you pay for in an option is usually about what you get, so buying it does not pay after costs.</p>
<p><b>Calls held 1 day to 1 month:</b> positive average return per trade in both test periods, largest at the monthly horizon. Win rates are 38-49%: most trades lose and a minority of big winners pays for them. The multi-day edge disappears if your real entry price is 10% worse than the model's; the monthly edge survives that stress, which makes the monthly hold the most robust of the four.</p>
<p><b>Position size:</b> one 30-delta SPY contract at today's price (${spy_now}) costs about $200-$600 depending on expiry, 4-12% of $5,000. Half-Kelly on these trades is about 4-16% of the account, so at $5K the right size is one contract per trade. The simulations show the catch: after a few losses a $600 contract becomes too large a share of the account to keep trading, so a monthly rule with positive expected value still ended the year below $5,000 in over half of the 2022-26 paths. The shorter multi-day trades, at about $250 a contract, avoid that trap.</p>
<p><b>QQQ:</b> the model shows much larger edges for QQQ, including same-day calls. No QQQ option history was available to check its prices, and its same-day result disagrees with SPY's, so treat QQQ as unverified until it is re-run with real QQQ quotes.</p>
<p><b>Next step:</b> paper trade the multi-day and monthly SPY call rules for 2-3 months with real Schwab fills, log each entry price against this model, then re-run the study with those quotes.</p></div>
</section>
<section id="results"><h2>Results by holding period</h2>
<p>EV per trade is the average return on the premium paid, after Schwab's $0.65 per contract each way, regulatory fees, and buying at the ask and selling at the bid. Dollar figures are for one contract at today's price.</p>
<h3>SPY</h3>{spy_table}
<h3>QQQ (option prices less certain, see method)</h3>{qqq_table}
<div class="grid">{hists}</div>
</section>
<section id="sizing"><h2>Position size math</h2>
<p>A long option can lose at most its premium, so the fraction of the account spent on premium is the fraction at risk. The growth-optimal (Kelly) fraction maximises the expected logarithm of the account, which is what compounding cares about. Because win rate and payoff are only estimates, full Kelly overbets; the size used here is the smaller of half-Kelly and the 25th percentile of Kelly across resampled histories, and zero if the edge is not statistically proven.</p>
<div class="grid">{sizing}</div>
</section>
<section id="robust"><h2>Robustness checks</h2>
<h3>Average return per trade by year, chosen rule, SPY</h3><p class="cap">2017-21 from the rule chosen on 2022-26, and 2022-26 from the rule chosen on 2017-21. A bear year such as 2022 is where call buying is tested.</p>
<div class="grid">{years}</div>
<h3>Stress tests, SPY</h3>
<div class="scroll"><table><thead><tr><th>Horizon</th><th>Test years</th><th>Base EV</th><th>Fill halfway to mid</th><th>All option prices +5% IV</th><th>Entry 5% over model</th><th>Entry 10% over model</th><th>Rules tried</th><th>Share of rules positive in test</th></tr></thead><tbody>{sens}</tbody></table></div>
<p class="cap">Entry over model is the key stress: the model's prices for 11-25 day 30-delta calls were about 8% below real quotes. Many rules were tried per horizon, so the best one looks better than it is; scoring it on years it was not chosen on is the check against that.</p>
<h3>Same contract, calls vs puts vs straddles, SPY</h3>
<div class="scroll"><table><thead><tr><th>Horizon</th><th>Test years</th><th>30-delta calls</th><th>30-delta puts</th><th>ATM straddle</th></tr></thead><tbody>{dirs}</tbody></table></div>
<p class="cap">Calls positive and puts negative over the same days means the edge is market direction, not cheap options.</p>
</section>
<section id="rules"><h2>Account rules that change the answer</h2>
<div class="grid">
<div class="panel"><h3>Pattern day trader rule</h3><p>In a margin account under $25,000, four or more day trades in five business days flags you as a pattern day trader and blocks day trading. Same-day options are a day trade every time. Multi-day holds avoid it.</p></div>
<div class="panel"><h3>Cash account</h3><p>A cash account is not subject to the PDT rule, but you can only trade with settled cash. Options settle the next business day, so money from a sale is usable again the next day; reusing it the same day risks a good-faith violation.</p></div>
<div class="panel"><h3>Never exercise</h3><p>The study always sells to close, never exercises, matching how you trade. Options near zero at expiry are left to expire, with no closing commission.</p></div>
</div></section>
<section id="method"><h2>Method and data</h2>
<div class="grid">
<div class="panel"><h3>Data (real)</h3><p>SPY and QQQ daily prices, Dec 2016 to {data_end}, unadjusted, checked against Yahoo Finance to the cent. VIX, VXN and VIX9D (Cboe implied volatility indexes) and the 13-week T-bill yield. Option prices are not historical quotes: free intraday or daily option history for the full period was not reachable from here.</p></div>
<div class="panel"><h3>Option prices (modeled, calibrated)</h3><p>Black-Scholes using the day's real implied-volatility index: at-the-money IV = {ratio} x VIX, a skew of {skew}, and VIX9D for short expiries. Checked against 479 real SPY quotes from DoltHub (28 dates, 2019-2026, 11-100 days to expiry): median error within 2% at the money, about 5-8% for 30-delta options. Spreads match the real median ($0.03-$0.05). Same-day options use VIX1D, whose median is 0.65 x VIX9D (2023-2026). QQQ has no free quote history: its model is set to carry the same volatility premium as SPY's, so treat QQQ results as less certain.</p></div>
<div class="panel"><h3>Trades</h3><p>Six entry rules (calls, puts, trend, mean reversion, straddle, straddle when IV is below realized) x expiries x 30 or 50 delta x exits, 270 setups per underlying. Signals use only data known at the time. Multi-day trades open at the close and are checked at each close; same-day trades open at the open and close 10 minutes before the bell, with stops judged from the day's high and low assuming the stop hit first. Each trade is scaled to today's price so fees and contract costs are current.</p></div>
<div class="panel"><h3>Limits</h3><p>Ten years, mostly a rising market; no 2008. Daily data cannot truly test intraday trading. Model prices, not real fills. Past drift may not continue: if the market falls for a year, call buying loses at every horizon. Not investment advice; this is a backtest for your own research.</p></div>
</div></section>
</main>
<footer><div class="w">Code: quantdb/research/holding_period.py (study), calibrate.py (quote check), report.py (this page). Regenerate with python -m quantdb.research.holding_period then python -m quantdb.research.report.</div></footer>
</body></html>
"""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="holding_period_report.html")
    a = ap.parse_args(argv)
    Path(a.out).write_text(build(Path(a.results)))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
