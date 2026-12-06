"""
Glass, additives and sintering tools for the Kaoline3D.

render() shows one tool at a time:
  1  V-T cooling-rate simulator        (how cooling rate changes Tg and density of a glass)
  2  Zachariasen glass-former verifier (pass/fail for the four rules, per cation)
  3  Processing-additives lookup table (PVA, PEG, deflocculants, lubricants, ...)
  4  Three-stage sintering visualiser

All numbers marked "illustrative" are teaching values, not measurements:
check them against your course notes and supplier datasheets.
"""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import pauling

_df = pauling._df
_plot = pauling._plot


# ===========================================================================
#  Shared: hexagonal tilings (honeycomb networks and grain structures)
# ===========================================================================
def hex_tiling(rows, cols, R=1.0, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    verts, cells = {}, []
    for r in range(rows):
        for q in range(cols):
            cx = R * math.sqrt(3) * (q + 0.5 * (r % 2))
            cy = R * 1.5 * r
            keys = []
            for k in range(6):
                a = math.radians(60 * k + 30)
                x, y = cx + R * math.cos(a), cy + R * math.sin(a)
                key = (round(x, 2), round(y, 2))
                if key not in verts:
                    verts[key] = np.array([x, y]) + rng.normal(0, jitter, 2)
                keys.append(key)
            cells.append(keys)
    edges = set()
    for keys in cells:
        for k in range(6):
            edges.add(tuple(sorted((keys[k], keys[(k + 1) % 6]))))
    return verts, cells, edges


# ===========================================================================
#  1. V-T cooling-rate simulator
# ===========================================================================
Q_REF = 10.0          # K/min : cooling rate at which the quoted Tg and density apply

GLASSES = {
    "Fused silica (SiO₂)": dict(Tg=1200.0, rho=2.20, ag=1.6e-6, ratio=3.0, Tm=1723.0, rho_c=2.33,
                                note="Tg ≈ 1100–1200 °C. Very viscous melt: crystallises so slowly that it forms a glass at any practical rate."),
    "Soda-lime-silica (window glass)": dict(Tg=550.0, rho=2.50, ag=27e-6, ratio=2.8, Tm=None, rho_c=None,
                                            note="Tg ≈ 520–580 °C, linear expansion ≈ 9 × 10⁻⁶ K⁻¹ (volumetric ≈ 27 × 10⁻⁶)."),
    "Borosilicate (Pyrex-type)": dict(Tg=540.0, rho=2.23, ag=9.8e-6, ratio=2.8, Tm=None, rho_c=None,
                                      note="Tg ≈ 510–565 °C depending on the source; linear expansion ≈ 3.3 × 10⁻⁶ K⁻¹."),
    "Polystyrene (organic glass, for comparison)": dict(Tg=100.0, rho=1.05, ag=2.2e-4, ratio=2.5, Tm=None, rho_c=None,
                                                        note="Same V–T behaviour in a polymer: Tg ≈ 100 °C, αᵥ(glass) ≈ 2.2 × 10⁻⁴, αᵥ(liquid) ≈ 5.5 × 10⁻⁴ K⁻¹."),
    "Custom": dict(Tg=500.0, rho=2.50, ag=2.0e-5, ratio=3.0, Tm=None, rho_c=None, note="Enter your own values."),
}


def vt_model(p, q, c):
    """Return a dict of functions/values for cooling at q K/min.  Tg(q) = Tg_ref + c·log10(q/q_ref)."""
    ag = p["ag"]
    al = ag * p["ratio"]
    v_rt = 1.0 / p["rho"]                                   # glass cooled at q_ref, measured at 25 °C
    v_tg = v_rt / (1.0 - ag * (p["Tg"] - 25.0))              # volume at Tg_ref (liquid line)

    def v_liq(T):
        return v_tg * (1.0 + al * (np.asarray(T) - p["Tg"]))

    def tg_of(qq):
        return p["Tg"] + c * math.log10(qq / Q_REF)

    def v_cool(T, qq):
        T = np.asarray(T, float)
        tg = tg_of(qq)
        return np.where(T >= tg, v_liq(T), v_liq(tg) + ag * v_tg * (T - tg))

    return dict(v_liq=v_liq, v_cool=v_cool, tg_of=tg_of, v_tg=v_tg, ag=ag, al=al)


def vt_figure(p, m, q, show_ref, crystal, zoom):
    t_hi = p["Tg"] + 260.0
    if crystal and p.get("Tm"):
        t_hi = max(t_hi, p["Tm"] + 60.0)
    T = np.linspace(25.0, t_hi, 500)
    fig = go.Figure()
    fig.add_scatter(x=T, y=m["v_liq"](T), name="Equilibrium (supercooled) liquid line", mode="lines",
                    line=dict(color="#999", dash="dash", width=2))
    if show_ref:
        fig.add_scatter(x=T, y=m["v_cool"](T, Q_REF), name=f"Cooled at {Q_REF:g} K/min (reference)",
                        mode="lines", line=dict(color="#ff6a4d", width=3, dash="dot"))
    fig.add_scatter(x=T, y=m["v_cool"](T, q), name=f"Cooled at {q:.3g} K/min", mode="lines",
                    line=dict(color="#2f6bff", width=4))
    tgq, tgr = m["tg_of"](q), m["tg_of"](Q_REF)
    fig.add_scatter(x=[tgq], y=[float(m["v_liq"](tgq))], mode="markers+text", text=[f"Tg = {tgq:.0f} °C"],
                    textposition="top right", marker=dict(size=12, color="#2f6bff"), showlegend=False)
    if crystal and p.get("Tm"):
        Tc = np.linspace(25.0, p["Tm"], 200)
        vm = float(m["v_liq"](p["Tm"]))
        v_c = vm * (p["rho"] / p["rho_c"]) + m["ag"] * m["v_tg"] * (Tc - p["Tm"])
        fig.add_scatter(x=Tc, y=v_c, name="Crystal (if it crystallises)", mode="lines", line=dict(color="#2ca02c", width=3))
        fig.add_scatter(x=[p["Tm"], p["Tm"]], y=[vm, vm * p["rho"] / p["rho_c"]], mode="lines",
                        line=dict(color="#2ca02c", width=3), showlegend=False)
    fig.update_layout(height=470, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Temperature (°C)",
                      yaxis_title="Specific volume (cm³/g)", legend=dict(orientation="h", y=-0.22))
    if zoom:
        lo, hi = min(tgq, tgr) - 160, max(tgq, tgr) + 160
        fig.update_xaxes(range=[lo, hi])
        sel = (T >= lo) & (T <= hi)
        ys = np.concatenate([m["v_liq"](T[sel]), m["v_cool"](T[sel], q)])
        pad = (ys.max() - ys.min()) * 0.08
        fig.update_yaxes(range=[ys.min() - pad, ys.max() + pad])
    return fig


def section_vt():
    st.markdown("### 1 · V–T cooling-rate simulator")
    st.markdown(
        "A liquid cooled fast enough to avoid crystallisation stays a **supercooled liquid** until its viscosity gets so high "
        "(≈ 10¹² Pa·s) that the atoms can no longer rearrange within the time of the experiment. The structure is then "
        "**frozen in** and the volume–temperature curve bends to the smaller *glass* slope. That bend is **Tg**.\n\n"
        "* **Fast cooling** → atoms fall out of equilibrium earlier → **higher Tg**, more free volume, **larger volume (lower density)**\n"
        "* **Slow cooling** → atoms keep up for longer → **lower Tg**, more compact structure, **denser glass**")
    c1, c2 = st.columns([1.3, 1])
    name = c1.selectbox("Glass", list(GLASSES), key="vt_glass")
    p = dict(GLASSES[name])
    if name == "Custom":
        cc = st.columns(4)
        p["Tg"] = cc[0].number_input("Tg at 10 K/min (°C)", 50.0, 1500.0, p["Tg"], 10.0, key="vt_tg")
        p["rho"] = cc[1].number_input("Density at 25 °C (g/cm³)", 0.8, 8.0, p["rho"], 0.05, key="vt_rho")
        p["ag"] = cc[2].number_input("αᵥ glass (10⁻⁶ K⁻¹)", 0.5, 400.0, p["ag"] * 1e6, 0.5, key="vt_ag") * 1e-6
        p["ratio"] = cc[3].number_input("αᵥ liquid / αᵥ glass", 1.2, 6.0, p["ratio"], 0.1, key="vt_ratio")
    c2.caption(p["note"])
    c3, c4 = st.columns(2)
    logq = c3.slider("Cooling rate: log₁₀(q / K·min⁻¹)", -2.0, 6.0, 1.0, 0.1, key="vt_logq",
                     help="0 = 1 K/min, 1 = 10 K/min (the reference), 3 = 1000 K/min, 6 = quenching")
    q = 10 ** logq
    c = c4.slider("Tg shift per decade of cooling rate (K)", 1.0, 15.0, 5.0, 0.5, key="vt_c",
                  help="Experiments on oxide glasses typically give a few K per decade of cooling rate; it depends on composition.")
    o1, o2, o3 = st.columns(3)
    show_ref = o1.checkbox("Show the 10 K/min reference curve", True, key="vt_ref")
    zoom = o2.checkbox("Zoom on the transition region", True, key="vt_zoom")
    crystal = o3.checkbox("Show crystallisation path (if available)", False, key="vt_cry", disabled=not p.get("Tm"),
                          help="Only for fused silica here (cristobalite is ≈ 6 % denser than the glass).")
    m = vt_model(p, q, c)
    _plot(vt_figure(p, m, q, show_ref, crystal and bool(p.get("Tm")), zoom))
    tgq, tgr = m["tg_of"](q), m["tg_of"](Q_REF)
    rho_q = 1.0 / float(m["v_cool"](25.0, q))
    a, b, d, e = st.columns(4)
    a.metric("Tg at this rate", f"{tgq:.0f} °C", f"{tgq - tgr:+.1f} K vs 10 K/min")
    b.metric("Density at 25 °C", f"{rho_q:.4f} g/cm³", f"{(rho_q / p['rho'] - 1) * 100:+.3f} %")
    d.metric("Specific volume at 25 °C", f"{1 / rho_q:.4f} cm³/g")
    e.metric("Equation used", "Tg = Tg,ref + c·log₁₀(q/q_ref)")
    st.markdown("**Worked table: same glass, four cooling rates**")
    rows = []
    for qq in (0.1, 10.0, 1e3, 1e5):
        rr = 1.0 / float(m["v_cool"](25.0, qq))
        rows.append({"Cooling rate (K/min)": f"{qq:g}", "Tg (°C)": round(m["tg_of"](qq), 1),
                     "Density at 25 °C (g/cm³)": round(rr, 4), "Δρ vs 10 K/min (%)": round((rr / p["rho"] - 1) * 100, 3)})
    _df(pd.DataFrame(rows))
    st.caption("**Model:** the liquid line has slope αᵥ(liquid), the glass line slope αᵥ(glass); Tg(q) shifts by c per decade of q. "
               "The parameters are *illustrative* textbook-level values: the **trend** (faster cooling → higher Tg, lower density) is "
               "what to learn. Real density changes between rapidly cooled and annealed silicate glasses are of order 0.1 %. "
               "Annealing is controlled slow cooling through Tg to relieve stress and settle the structure.")


# ===========================================================================
#  2. Zachariasen rules
# ===========================================================================
CATIONS = {
    "Si⁴⁺": dict(z=4, cns=[4], cn0=4, ox="SiO₂", cls="Network former", note="SiO₄ tetrahedra, all four corners shared."),
    "B³⁺": dict(z=3, cns=[3, 4], cn0=3, ox="B₂O₃", cls="Network former", note="BO₃ triangles; BO₄ appears when modifier oxides are added."),
    "Ge⁴⁺": dict(z=4, cns=[4], cn0=4, ox="GeO₂", cls="Network former", note="GeO₄ tetrahedra, like silica."),
    "P⁵⁺": dict(z=5, cns=[4], cn0=4, ox="P₂O₅", cls="Network former", note="PO₄ tetrahedra with one terminal P=O oxygen."),
    "As³⁺": dict(z=3, cns=[3], cn0=3, ox="As₂O₃", cls="Network former", note="AsO₃ pyramids."),
    "Al³⁺": dict(z=3, cns=[4, 5, 6], cn0=4, ox="Al₂O₃", cls="Intermediate", note="CN 4 in aluminosilicate glasses (charge-balanced by Na⁺/Ca²⁺); CN 6 in crystalline Al₂O₃. Try CN 6: all rules fail."),
    "Ti⁴⁺": dict(z=4, cns=[4, 5, 6], cn0=6, ox="TiO₂", cls="Intermediate", note="Mostly CN 6 (fails every rule). Try CN 4: as TiO₄ it could join a network, which is why Ti enters some glasses but needs a real former."),
    "Zr⁴⁺": dict(z=4, cns=[6, 7, 8], cn0=8, ox="ZrO₂", cls="Intermediate", note="High CN; acts mainly as a stabiliser/modifier."),
    "Be²⁺": dict(z=2, cns=[4], cn0=4, ox="BeO", cls="Intermediate", note="BeO alone does not form a glass (BeF₂ does)."),
    "Zn²⁺": dict(z=2, cns=[4, 6], cn0=4, ox="ZnO", cls="Intermediate", note="CN 4 or 6 depending on the glass."),
    "Pb²⁺": dict(z=2, cns=[4, 6], cn0=4, ox="PbO", cls="Intermediate", note="Forms glasses only together with other oxides."),
    "Mg²⁺": dict(z=2, cns=[4, 6], cn0=6, ox="MgO", cls="Modifier", note="Mostly CN 6."),
    "Ca²⁺": dict(z=2, cns=[6, 8], cn0=6, ox="CaO", cls="Modifier", note="Stabiliser: improves chemical durability."),
    "Ba²⁺": dict(z=2, cns=[8, 10], cn0=8, ox="BaO", cls="Modifier", note="Large cation, high CN."),
    "Na⁺": dict(z=1, cns=[6, 8], cn0=6, ox="Na₂O", cls="Modifier", note="Breaks Si–O–Si bridges, creating non-bridging oxygens; lowers viscosity and Tg."),
    "K⁺": dict(z=1, cns=[8, 9], cn0=8, ox="K₂O", cls="Modifier", note="Like Na₂O but larger."),
    "Li⁺": dict(z=1, cns=[4, 6], cn0=4, ox="Li₂O", cls="Modifier", note="Strong flux."),
}


def zach_eval(z, cn):
    """Zachariasen's four rules for an oxide A_mO_n with cation charge z and coordination number cn."""
    x = z / 2.0                                  # oxygen atoms per cation in the oxide (AO_x)
    cn_o = cn / x                                # cations around each oxygen
    b = 2.0 * (cn - x)                           # corners of each polyhedron shared with a neighbour
    r1 = cn_o <= 2.0 + 1e-9
    r2 = cn <= 4
    r3 = (z >= 3) and (cn <= 4)
    r4 = r1 and (3.0 - 1e-9 <= b <= cn + 1e-9)
    return dict(x=x, cn_o=cn_o, b=b, r1=r1, r2=r2, r3=r3, r4=r4)


def network_figure():
    """2-D picture of Zachariasen's idea: same building units, ordered (crystal) vs random (glass)."""
    fig = go.Figure()
    rows, cols = 6, 7
    for k, (title, jit, seed, xoff) in enumerate((("Crystal: units AND long-range order", 0.0, 0, 0.0),
                                                 ("Glass: same units, no long-range order", 0.17, 3, 14.0))):
        verts, cells, edges = hex_tiling(rows, cols, 1.0, jit, seed)
        segs_x, segs_y, ox, oy = [], [], [], []
        for a, b in edges:
            pa, pb = verts[a], verts[b]
            segs_x += [pa[0] + xoff, pb[0] + xoff, None]
            segs_y += [pa[1], pb[1], None]
            ox.append((pa[0] + pb[0]) / 2 + xoff)
            oy.append((pa[1] + pb[1]) / 2)
        fig.add_scatter(x=segs_x, y=segs_y, mode="lines", line=dict(color="#555", width=2), hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=[v[0] + xoff for v in verts.values()], y=[v[1] for v in verts.values()], mode="markers",
                        marker=dict(size=13, color="#2f6bff"), name="Cation (e.g. B, Si)" if k == 0 else None,
                        showlegend=(k == 0), hoverinfo="skip")
        fig.add_scatter(x=ox, y=oy, mode="markers", marker=dict(size=8, color="#e63946"),
                        name="Bridging oxygen" if k == 0 else None, showlegend=(k == 0), hoverinfo="skip")
        fig.add_annotation(x=xoff + 5.2, y=-1.5, text=title, showarrow=False, font=dict(size=13))
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=0, b=0), xaxis=dict(visible=False, scaleanchor="y"),
                      yaxis=dict(visible=False), legend=dict(orientation="h", y=1.04))
    return fig


def section_zachariasen():
    st.markdown("### 2 · Zachariasen glass-former rule verifier")
    st.markdown(
        "Zachariasen (1932) asked: why do SiO₂, B₂O₃, GeO₂, P₂O₅ form glasses but MgO or Na₂O do not? A glass needs an "
        "**open random network** whose energy is about the same as the crystal's. For an oxide **A**ₘ**O**ₙ he proposed four rules:")
    _df(pd.DataFrame([
        ("1", "An oxygen atom is bonded to **no more than 2** cations", "CN(O) = CN(A) ÷ (O per A) ≤ 2"),
        ("2", "The number of oxygens around a cation is **small (3 or 4)**", "CN(A) ≤ 4"),
        ("3", "The oxygen polyhedra share **corners only**, not edges or faces", "high charge, low CN (Pauling rule 3): z ≥ 3 and CN ≤ 4"),
        ("4", "**At least 3 corners** of each polyhedron are shared", "bridging oxygens per cation b = 2(CN − x) ≥ 3,  x = z/2"),
    ], columns=["Rule", "Statement", "How this tool tests it"]))
    ion = st.selectbox("Choose a cation", list(CATIONS), key="zach_ion")
    d = CATIONS[ion]
    cn = d["cn0"]
    if len(d["cns"]) > 1:
        cn = st.selectbox("Coordination number to test", d["cns"], index=d["cns"].index(d["cn0"]), key=f"zach_cn_{ion}",
                          help="Some cations adopt more than one CN. Change it and watch the rules flip.")
    r = zach_eval(d["z"], cn)
    st.markdown(f"**{d['ox']}**  (cation {ion}: z = +{d['z']}, CN = {cn}, {r['x']:g} O per cation)")
    rows = [
        ("1 · O bonded to ≤ 2 cations", f"CN(O) = {cn} ÷ {r['x']:g} = {r['cn_o']:.2f}", r["r1"]),
        ("2 · CN of cation is 3 or 4", f"CN = {cn}", r["r2"]),
        ("3 · Corner sharing only (heuristic)", f"z = {d['z']}, CN = {cn}", r["r3"]),
        ("4 · ≥ 3 corners shared", (f"b = 2({cn} − {r['x']:g}) = {r['b']:g}" if r["b"] <= cn + 1e-9
                                     else f"b = {r['b']:g} > CN: oxygen would need > 2 cations"), r["r4"]),
    ]
    _df(pd.DataFrame([{"Rule": a, "Computed": b, "Status": "✔ pass" if ok else "✘ fail"} for a, b, ok in rows]))
    n_ok = sum(ok for _, _, ok in rows)
    if n_ok == 4:
        st.success(f"**{ion} passes all four rules → glass former.** {d['note']}")
    elif n_ok >= 2:
        st.warning(f"**{n_ok}/4 rules passed → cannot form a glass alone (intermediate).** {d['note']}")
    elif n_ok == 1:
        st.warning(f"**Only {n_ok}/4 rule passed → borderline: behaves as an intermediate or a modifier, not a glass former.** {d['note']}")
    else:
        st.error(f"**0/4 rules passed → network modifier.** {d['note']}")
    textbook = d["cls"]
    agree = ("former" in textbook.lower() and n_ok == 4) or ("intermediate" in textbook.lower() and 1 <= n_ok <= 3) \
        or ("modifier" in textbook.lower() and n_ok <= 1)
    st.caption(f"Textbook classification of {d['ox']}: **{textbook}**"
               + ("  (agrees with the rules)." if agree else "  (differs at this CN: the rules are only a guide)."))
    st.markdown("**Why it matters: the same building units, with and without long-range order**")
    _plot(network_figure())
    st.caption("2-D sketch after Zachariasen: left, a crystalline A₂O₃ network; right, a glass of the same triangular units "
               "joined at corners with randomly distorted angles. Short-range order is the same; long-range order is lost.")
    with st.expander("Compare all cations at their usual CN"):
        out = []
        for k, v in CATIONS.items():
            rr = zach_eval(v["z"], v["cn0"])
            out.append({"Cation": k, "Oxide": v["ox"], "CN": v["cn0"], "CN(O)": round(rr["cn_o"], 2),
                        "R1": "✔" if rr["r1"] else "✘", "R2": "✔" if rr["r2"] else "✘",
                        "R3": "✔" if rr["r3"] else "✘", "R4": "✔" if rr["r4"] else "✘",
                        "Rules passed": sum((rr["r1"], rr["r2"], rr["r3"], rr["r4"])), "Textbook": v["cls"]})
        _df(pd.DataFrame(out))
        st.caption("Rule 3 is a heuristic based on Pauling's rule for corner sharing. Modifier oxides (Na₂O, CaO …) "
                   "break up the network by adding non-bridging oxygens, which is why they lower Tg and viscosity.")


# ===========================================================================
#  3. Processing additives lookup
# ===========================================================================
PROCESSES = ["Dry / semi-dry pressing", "Spray drying / granulation", "Slip casting", "Tape casting", "Extrusion",
             "Injection moulding", "Glazing"]

ADDITIVES = [
    dict(Additive="PVA (polyvinyl alcohol)", Class="Binder", Carrier="Water",
         Processes=["Dry / semi-dry pressing", "Spray drying / granulation", "Tape casting"],
         Dosage="0.5–3 (usually 1–2; added as a 5–10 wt % solution)",
         Function="Adsorbs on particles and forms polymer bridges and films → green strength, granule deformability, edge strength",
         Burnout="Mostly 200–450 °C (hold slowly; gone by ≈ 500 °C); very little ash",
         Notes="Degree of hydrolysis (87–99 %) and molecular weight set solubility and strength. Too much → springback and lamination. Usually plasticised with PEG or glycerol; hygroscopic."),
    dict(Additive="PEG (polyethylene glycol)", Class="Plasticiser / lubricant", Carrier="Water or alcohol",
         Processes=["Dry / semi-dry pressing", "Spray drying / granulation", "Tape casting", "Extrusion"],
         Dosage="0.5–2 (often 10–50 % of the binder mass)",
         Function="Lowers the glass-transition temperature of PVA/PVB films (more flexible, less brittle) and lubricates particle sliding during pressing",
         Burnout="≈ 200–400 °C; no residue",
         Notes="Molecular weight 200–20 000: low-MW liquids plasticise strongly but are hygroscopic; high-MW waxy solids act more like binders/lubricants. Excess → soft, sticky green body."),
    dict(Additive="PVB (polyvinyl butyral)", Class="Binder", Carrier="Organic solvent (ethanol / toluene / MEK)",
         Processes=["Tape casting"],
         Dosage="≈ 5–15 (tape casting)",
         Function="Forms a tough flexible film as the solvent evaporates; high green strength",
         Burnout="≈ 300–500 °C",
         Notes="Used with a plasticiser such as PEG; solvents are flammable and toxic. Standard for alumina substrates and multilayer capacitors."),
    dict(Additive="Methylcellulose", Class="Binder / rheology modifier", Carrier="Water",
         Processes=["Extrusion"],
         Dosage="2–8 (extrusion)",
         Function="Makes a plastic, shape-retaining paste; gels on heating so the extrudate stiffens",
         Burnout="≈ 250–500 °C",
         Notes="Thermal gelation at ≈ 50–70 °C helps honeycomb and tube extrudates hold shape. Too fast a burnout can leave carbon."),
    dict(Additive="CMC (sodium carboxymethylcellulose)", Class="Binder / thickener", Carrier="Water",
         Processes=["Slip casting", "Extrusion", "Glazing"],
         Dosage="0.1–1",
         Function="Raises viscosity and dry strength; keeps solids suspended in slips and glazes",
         Burnout="≈ 250–400 °C; leaves a sodium residue",
         Notes="Can ferment in storage (add a biocide); strongly affects rheology, so dose carefully."),
    dict(Additive="Starch / dextrin", Class="Binder / pore former", Carrier="Water",
         Processes=["Dry / semi-dry pressing", "Slip casting"],
         Dosage="1–5 as binder (10–30 when used to make pores)",
         Function="Gel or adhesive bonding in the green body; burns out to leave porosity",
         Burnout="≈ 250–500 °C; can leave ash or carbon",
         Notes="Cheap and clean; degrades biologically in wet slips."),
    dict(Additive="Sodium silicate (water glass)", Class="Deflocculant", Carrier="Water",
         Processes=["Slip casting", "Glazing"],
         Dosage="0.1–0.5 (clay-based slips)",
         Function="Supplies Na⁺ and silicate/OH⁻: raises the zeta potential of clay particles and removes Ca²⁺ → lower viscosity at less water",
         Burnout="Inorganic: stays as Na₂O–SiO₂ glassy flux",
         Notes="The optimum dose is the viscosity minimum; over-deflocculation raises viscosity again and makes casts stick or crack. Often paired with Na₂CO₃."),
    dict(Additive="Sodium polyacrylate", Class="Deflocculant / dispersant", Carrier="Water",
         Processes=["Slip casting", "Spray drying / granulation"],
         Dosage="0.1–0.5",
         Function="Anionic polyelectrolyte giving electrosteric repulsion; very effective at a low dose",
         Burnout="≈ 300–500 °C; leaves Na₂CO₃/Na₂O residue",
         Notes="Molecular weight ≈ 2 000–10 000 disperses best; very high MW can flocculate by bridging."),
    dict(Additive="Ammonium polyacrylate / polymethacrylate", Class="Deflocculant / dispersant", Carrier="Water",
         Processes=["Slip casting", "Tape casting", "Spray drying / granulation"],
         Dosage="0.2–1",
         Function="Electrosteric dispersant for alumina, zirconia, titania; contains no alkali",
         Burnout="≈ 200–500 °C; no metallic residue",
         Notes="Works best at slightly basic pH (≈ 8–10 for alumina); preferred for high-purity ceramics."),
    dict(Additive="STPP / SHMP (sodium poly- / hexametaphosphate)", Class="Deflocculant", Carrier="Water",
         Processes=["Slip casting"],
         Dosage="0.05–0.3",
         Function="Polyphosphate anions adsorb on particle edges and sequester Ca²⁺ and Mg²⁺",
         Burnout="Inorganic: leaves P₂O₅ (a flux)",
         Notes="Hydrolyses to orthophosphate on storage or heating and loses its effect, so use freshly made solution."),
    dict(Additive="Sodium carbonate (soda ash)", Class="Deflocculant (co-additive)", Carrier="Water",
         Processes=["Slip casting"],
         Dosage="0.05–0.3",
         Function="Precipitates Ca²⁺/Mg²⁺ as carbonates and raises pH so Na⁺ can exchange onto the clay",
         Burnout="Inorganic: remains as Na₂O flux (Na₂CO₃ melts at 851 °C)",
         Notes="Used together with sodium silicate to get the lowest viscosity."),
    dict(Additive="Stearic acid", Class="Lubricant", Carrier="Dry powder or emulsion",
         Processes=["Dry / semi-dry pressing"],
         Dosage="0.5–2",
         Function="Coats particles and the die wall → lower friction, ejection force and density gradients",
         Burnout="≈ 200–400 °C; no residue",
         Notes="Melts at ≈ 69 °C so it can smear; too much weakens the green body."),
    dict(Additive="Zinc stearate", Class="Lubricant", Carrier="Dry powder",
         Processes=["Dry / semi-dry pressing"],
         Dosage="0.2–1",
         Function="Die-wall and inter-particle lubricant",
         Burnout="≈ 300–450 °C; leaves ZnO",
         Notes="ZnO residue can contaminate high-purity ceramics; common for ferrites and metal powders."),
    dict(Additive="Magnesium stearate", Class="Lubricant", Carrier="Dry powder",
         Processes=["Dry / semi-dry pressing"],
         Dosage="0.2–1",
         Function="Die-wall and inter-particle lubricant",
         Burnout="≈ 300–450 °C; leaves MgO",
         Notes="MgO residue is harmless in MgO, alumina or spinel bodies. Hydrophobic: may reduce granule bonding."),
    dict(Additive="Paraffin wax", Class="Binder / lubricant", Carrier="Melt or emulsion",
         Processes=["Dry / semi-dry pressing", "Injection moulding"],
         Dosage="1–3 for pressing; ≈ 10–25 for the whole wax-based injection-moulding binder",
         Function="Low-melting (≈ 50–70 °C) wax lubricates and bonds; the melt gives flow in moulding",
         Burnout="Melts and evaporates ≈ 150–400 °C; needs slow thermal or wicking debinding",
         Notes="Fast heating causes bloating and cracks; wicking into a powder bed removes it gently."),
]


def section_additives():
    st.markdown("### 3 · Processing and additives lookup")
    st.caption("Typical ranges from ceramic-processing textbooks and industry practice, for orientation only. "
               "Always confirm doses with the supplier's datasheet, your course notes or a trial (dosage is wt % of dry powder).")
    df = pd.DataFrame(ADDITIVES)
    classes = sorted({c for c in df["Class"]})
    c1, c2, c3 = st.columns([1.4, 1.4, 1])
    grp = c1.multiselect("Show", ["Binder", "Plasticiser", "Deflocculant", "Lubricant"],
                         default=["Binder", "Plasticiser", "Deflocculant", "Lubricant"], key="ad_class",
                         help="Matches any additive whose class contains the word.")
    proc = c2.multiselect("Used in process", PROCESSES, key="ad_proc", placeholder="All processes")
    text = c3.text_input("Search", key="ad_text", placeholder="e.g. residue, Na, burnout")
    mask = df["Class"].apply(lambda s: any(g.lower() in s.lower() for g in grp)) if grp else df["Class"].apply(lambda s: False)
    if proc:
        mask &= df["Processes"].apply(lambda ps: any(p in ps for p in proc))
    if text:
        t = text.lower()
        mask &= df.apply(lambda r: t in " ".join(str(v) for v in r.values).lower(), axis=1)
    view = df[mask].copy()
    view["Used in"] = view["Processes"].apply(lambda ps: ", ".join(ps))
    cols = ["Additive", "Class", "Carrier", "Used in", "Dosage", "Function", "Burnout", "Notes"]
    st.markdown(f"**{len(view)} of {len(df)} additives**")
    _df(view[cols].rename(columns={"Dosage": "Typical dose (wt %)", "Burnout": "Burn-out / residue"}))
    st.markdown("**Compare side by side**")
    pick = st.multiselect("Choose 2–4 additives", list(df["Additive"]),
                          default=["PVA (polyvinyl alcohol)", "PEG (polyethylene glycol)"], max_selections=4, key="ad_cmp")
    if len(pick) >= 2:
        cmp = df[df["Additive"].isin(pick)].copy()
        cmp["Used in"] = cmp["Processes"].apply(lambda ps: ", ".join(ps))
        T = cmp.set_index("Additive")[["Class", "Carrier", "Used in", "Dosage", "Function", "Burnout", "Notes"]].T
        T.index = ["Class", "Carrier", "Used in", "Typical dose (wt %)", "Function", "Burn-out / residue", "Notes"]
        T = T[pick]
        T.insert(0, "Property", T.index)
        _df(T.reset_index(drop=True))
    else:
        st.info("Pick at least two additives to compare.")
    with st.expander("How the four groups work together"):
        st.markdown(
            "* **Deflocculant** (slip casting, spray drying): makes the slurry fluid with as little water as possible, so the cast or granule is dense.\n"
            "* **Binder** (PVA, PVB, methylcellulose): glues the powder after drying → green strength.\n"
            "* **Plasticiser** (PEG, glycerol): softens the binder film so the green body is flexible, not brittle.\n"
            "* **Lubricant** (stearates, stearic acid, wax): lets particles and the die wall slide → uniform density, easy ejection.\n\n"
            "All organics must be burned out slowly (typically 200–500 °C hold) before sintering, or the gas pressure causes cracks and bloating.")


# ===========================================================================
#  4. Three-stage sintering
# ===========================================================================
STAGES = {
    "Stage 1 – Initial": dict(lo=0.60, hi=0.65),
    "Stage 2 – Intermediate": dict(lo=0.65, hi=0.90),
    "Stage 3 – Final": dict(lo=0.90, hi=0.99),
}


def stage_rho(stage, p, rho_g):
    """Relative density at progress p (0-1) inside a stage; stage 1 starts at the green density."""
    if stage == 1:
        return rho_g + 0.05 * p
    if stage == 2:
        return (rho_g + 0.05) + (0.90 - rho_g - 0.05) * p
    return 0.90 + 0.09 * p
BG = "#1d2433"
GRAIN = "#e3c9a8"


def _shrink(rho, rho_g):
    return 1.0 - (rho_g / rho) ** (1.0 / 3.0)


def _fig_base(xr, yr):
    fig = go.Figure()
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor=BG, paper_bgcolor=BG,
                      xaxis=dict(visible=False, range=xr, scaleanchor="y"), yaxis=dict(visible=False, range=yr), showlegend=False)
    return fig


def stage1_figure(p, rho_g):
    s = _shrink(rho_g + 0.05 * p, rho_g)
    neck = 0.05 + 0.35 * p                       # x/a
    d = 2.0 * (1.0 - s)
    fig = _fig_base([-0.5, 10.5], [-0.5, 10.5])
    pts = []
    for r in range(5):                           # loose (square) packing: the open pore network stays visible
        for q in range(5):
            pts.append((d * q + 1.0, d * r + 1.0))
    for i, (x1, y1) in enumerate(pts):
        for j in range(i + 1, len(pts)):
            x2, y2 = pts[j]
            if math.hypot(x2 - x1, y2 - y1) < d * 1.05:
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                fig.add_shape(type="circle", x0=mx - neck, x1=mx + neck, y0=my - neck, y1=my + neck, fillcolor=GRAIN,
                              line=dict(color=GRAIN, width=0), layer="below")
    for x, y in pts:
        fig.add_shape(type="circle", x0=x - 1, x1=x + 1, y0=y - 1, y1=y + 1, fillcolor=GRAIN, line=dict(color="#7a5f3f", width=1.5))
    return fig, neck


def stage2_figure(p):
    fig = _fig_base([-0.5, 13.0], [-1.0, 11.0])
    verts, cells, edges = hex_tiling(7, 8, 1.15, 0.06, 4)
    for keys in cells:
        path = "M " + " L ".join(f"{verts[k][0]:.3f} {verts[k][1]:.3f}" for k in keys) + " Z"
        fig.add_shape(type="path", path=path, fillcolor=GRAIN, line=dict(color=GRAIN, width=0))
    width = 12.0 * (1 - p) + 1.5
    pinched = p > 0.85
    xs, ys = [], []
    for a, b in edges:
        pa, pb = verts[a], verts[b]
        xs += [pa[0], pb[0], None]
        ys += [pa[1], pb[1], None]
    fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=BG, width=width, dash="dot" if pinched else "solid"),
                    hoverinfo="skip")
    rad = 0.12 + 0.12 * (1 - p)
    if pinched:
        for v in verts.values():
            fig.add_shape(type="circle", x0=v[0] - rad, x1=v[0] + rad, y0=v[1] - rad, y1=v[1] + rad, fillcolor=BG, line=dict(width=0))
    return fig


def stage3_figure(p):
    fig = _fig_base([-0.5, 13.0], [-1.0, 11.0])
    R = 1.5 * (1 + 0.6 * p)
    cols = int(13.0 / (math.sqrt(3) * R)) + 2
    rows = int(11.0 / (1.5 * R)) + 2
    verts, cells, edges = hex_tiling(rows, cols, R, 0.05, 7)
    for keys in cells:
        path = "M " + " L ".join(f"{verts[k][0]:.3f} {verts[k][1]:.3f}" for k in keys) + " Z"
        fig.add_shape(type="path", path=path, fillcolor=GRAIN, line=dict(color="#8a6d4b", width=1.5))
    rng = np.random.default_rng(11)
    keep = 0.95 * (1 - p) + 0.12
    rad = 0.30 * (1 - 0.75 * p) * R / 1.5
    for v in verts.values():
        if rng.random() < keep:
            fig.add_shape(type="circle", x0=v[0] - rad, x1=v[0] + rad, y0=v[1] - rad, y1=v[1] + rad, fillcolor=BG, line=dict(width=0))
    for e in list(edges)[::7]:
        if rng.random() < keep * 0.6:
            a, b = verts[e[0]], verts[e[1]]
            m = (a + b) / 2
            r2 = rad * 0.7
            fig.add_shape(type="circle", x0=m[0] - r2, x1=m[0] + r2, y0=m[1] - r2, y1=m[1] + r2, fillcolor=BG, line=dict(width=0))
    return fig, R


def densification_curve():
    t = np.linspace(0, 10, 300)
    rho = 0.60 + 0.395 * (1 - np.exp(-(t / 3.2) ** 0.8))
    fig = go.Figure()
    for (nm, s), col in zip(STAGES.items(), ("#cfe2ff", "#ffe8c2", "#d9f2d9")):
        fig.add_hrect(y0=s["lo"], y1=s["hi"], fillcolor=col, opacity=0.6, line_width=0, annotation_text=nm.split(" – ")[0],
                      annotation_position="right")
    fig.add_scatter(x=t, y=rho, mode="lines", line=dict(color="#2f6bff", width=4), name="Relative density")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Time at temperature (schematic)",
                      yaxis_title="Relative density", yaxis=dict(range=[0.55, 1.0]), showlegend=False)
    return fig


def _stage_metrics(rho, rho_g, extra):
    a, b, c, d = st.columns(4)
    a.metric("Relative density", f"{rho * 100:.1f} %")
    b.metric("Porosity", f"{(1 - rho) * 100:.1f} %")
    c.metric("Linear shrinkage", f"{_shrink(rho, rho_g) * 100:.1f} %")
    d.metric(*extra)


def section_sintering():
    st.markdown("### 4 · Three-stage sintering visualiser")
    st.markdown(
        "**Sintering** turns a porous powder compact into a dense solid below the melting point. The **driving force** is the "
        "drop in surface energy: solid–vapour area (γₛᵥ) is replaced by lower-energy grain boundaries (γ_gb). "
        "Atoms move by diffusion (surface, lattice, grain boundary), viscous flow or evaporation–condensation. "
        "The microstructure evolves through three overlapping stages (boundaries vary by textbook by a few %):")
    _plot(densification_curve())
    g1, g2 = st.columns([1, 2])
    rho_g = g1.slider("Green density (relative)", 0.45, 0.70, 0.60, 0.01, key="sn_green",
                      help="Relative density of the pressed powder compact before firing.")
    g2.markdown("**Linear shrinkage** (isotropic, no mass loss):  ΔL/L₀ = 1 − (ρ_green / ρ)^(1/3).  "
                "Worked example: green 60 % → 95 % dense gives 1 − (0.60/0.95)^(1/3) = **14.2 %** linear shrinkage; "
                "the part must be pressed oversize by this factor.")
    t1, t2, t3 = st.tabs(list(STAGES))
    with t1:
        p = st.slider("Progress within stage 1", 0.0, 1.0, 0.5, 0.05, key="sn_p1")
        rho = stage_rho(1, p, rho_g)
        fig, neck = stage1_figure(p, rho_g)
        _plot(fig)
        _stage_metrics(rho, rho_g, ("Neck ratio x/a", f"{neck:.2f}"))
        st.markdown(
            "**What you see:** particles keep their shape and touch at **necks** whose radius *x* grows. Pores form one connected, open network.\n\n"
            "| Feature | Stage 1 |\n|---|---|\n| Relative density | green density → +5 % (≈ 60 → 65 %) |\n| Neck ratio x/a | 0 → ≈ 0.3 (up to 0.4–0.5) |\n"
            "| Linear shrinkage | ≈ 3–5 % at most |\n| Pores | open, interconnected, irregular |\n| Grain growth | negligible |\n"
            "| Main paths | **surface diffusion** and **evaporation–condensation** (neck growth, *no* shrinkage); "
            "grain-boundary and lattice diffusion from the boundary (shrinkage) begin |\n\n"
            "**Key idea:** only mechanisms that take atoms *from the grain boundary* to the neck densify the body. Surface diffusion and "
            "vapour transport make strong necks but no shrinkage (the particle centres do not approach).")
    with t2:
        p = st.slider("Progress within stage 2", 0.0, 1.0, 0.4, 0.05, key="sn_p2")
        rho = stage_rho(2, p, rho_g)
        _plot(stage2_figure(p))
        _stage_metrics(rho, rho_g, ("Pore channels", "pinching off" if p > 0.85 else "continuous"))
        st.markdown(
            "**What you see:** grains are now polyhedra (≈ 14-sided tetrakaidecahedra in 3-D) and the pores are **continuous cylindrical channels along "
            "the grain edges**. The channels shrink as atoms diffuse from the boundaries; near the end they become unstable and break up "
            "into isolated pores (Rayleigh instability).\n\n"
            "| Feature | Stage 2 |\n|---|---|\n| Relative density | ≈ 65 → 90 % (most of the densification) |\n"
            "| Pores | continuous channels on grain edges, still open |\n| Grain growth | begins; pores on boundaries hold it back |\n"
            "| Main path | **grain-boundary diffusion** (plus lattice diffusion from the boundary) |\n| Ends when | channels pinch off at ≈ 90–92 % density |\n\n"
            "**Key idea:** keep grain growth slow in this stage. Large grains mean longer diffusion paths and lower densification rate.")
    with t3:
        p = st.slider("Progress within stage 3", 0.0, 1.0, 0.4, 0.05, key="sn_p3")
        rho = stage_rho(3, p, rho_g)
        fig, R = stage3_figure(p)
        _plot(fig)
        _stage_metrics(rho, rho_g, ("Relative grain size", f"{(1 + 0.6 * p):.2f} ×"))
        st.markdown(
            "**What you see:** the remaining porosity is **closed**: small, rounded pores sitting at grain corners (four-grain junctions). "
            "Densification slows down and grains coarsen.\n\n"
            "| Feature | Stage 3 |\n|---|---|\n| Relative density | ≈ 90 → 99 %+ |\n| Pores | isolated, spherical, at grain corners |\n"
            "| Grain growth | faster than before |\n| Limit | gas trapped in closed pores pushes back: p ≈ 2γ/r |\n\n"
            "**Key idea:** if a grain boundary breaks away from its pores, the pores end up inside the grain and are almost impossible to remove. "
            "That is why additives that slow boundary motion (e.g. MgO in Al₂O₃), controlled heating rates, vacuum or hot isostatic pressing are used to reach full density.")
    st.markdown("**Pore shape and the dihedral angle**")
    r = st.slider("Grain-boundary energy ÷ surface energy (γ_gb / γ_sv)", 0.05, 1.9, 0.7, 0.05, key="sn_dih")
    psi = 2 * math.degrees(math.acos(min(1.0, r / 2.0)))
    st.markdown(f"Equilibrium **dihedral angle** ψ at a pore–boundary junction: cos(ψ/2) = γ_gb / (2 γ_sv)  →  ψ = **{psi:.0f}°**.  "
                + ("Small ψ: pores are lens-shaped and sit stably on boundaries (hard to remove)." if psi < 90 else
                   "Large ψ: pores are nearly round and shrink readily; sintering to full density is easy." if psi > 140 else
                   "Intermediate ψ: pores shrink if they have enough neighbouring grains (coordination number above a critical value)."))
    st.caption("The stage boundaries, ranges and shrinkage values are textbook-level approximations to teach the sequence; "
               "real powders overlap the stages and depend on particle size, temperature and green density.")


# ===========================================================================
#  Entry point
# ===========================================================================
TOOLS = {
    "vt": "1 · V–T cooling rate",
    "zach": "2 · Zachariasen rules",
    "add": "3 · Additives lookup",
    "sint": "4 · Sintering stages",
}


def render():
    st.subheader("Glass, processing and sintering tools")
    sel = st.radio("Tool", list(TOOLS), format_func=TOOLS.get, horizontal=True, key="ct_tool", label_visibility="collapsed")
    st.divider()
    {"vt": section_vt, "zach": section_zachariasen, "add": section_additives, "sint": section_sintering}[sel]()
