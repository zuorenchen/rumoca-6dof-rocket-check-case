#!/usr/bin/env python3
"""Generate deterministic C99, Modelica (optional), and static-shot JSON from HL20_aero.dml."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DML_PATH = REPO_ROOT / "reference" / "hl20" / "HL20_aero.dml"
C_OUT_H = REPO_ROOT / "sim" / "c" / "hl20_aero.h"
C_OUT_C = REPO_ROOT / "sim" / "c" / "hl20_aero.c"
SHOTS_JSON = REPO_ROOT / "params" / "cases" / "reentry" / "hl20_static_shots.json"
MO_OUT = REPO_ROOT / "RocketModel" / "Generated" / "HL20Aero.mo"

NS = {
    "d": "http://daveml.org/2010/DAVEML",
    "m": "http://www.w3.org/1998/Math/MathML",
}
MATH_NS = "{http://www.w3.org/1998/Math/MathML}"

INPUT_ORDER = [
    "ALP_UNLIM",
    "BETA",
    "XMACH",
    "PB",
    "QB",
    "RB",
    "VRW",
    "H_rwy",
    "DBFUL",
    "DBFUR",
    "DBFLL",
    "DBFLR",
    "DWFL",
    "DWFR",
    "DRUD",
    "DLG",
]

OUTPUT_ORDER = ["CL", "CD", "CY", "CR", "CM", "CN"]

SIGNAL_NAME_TO_INPUT = {
    "angleOfAttack": "ALP_UNLIM",
    "angleOfSideslip": "BETA",
    "mach": "XMACH",
    "bodyAngularRate_Roll": "PB",
    "bodyAngularRate_Pitch": "QB",
    "bodyAngularRate_Yaw": "RB",
    "trueAirspeed": "VRW",
    "heightOfCgWrtRwy": "H_rwy",
    "upperLeftBodyFlapDeflection": "DBFUL",
    "upperRightBodyFlapDeflection": "DBFUR",
    "lowerLeftBodyFlapDeflection": "DBFLL",
    "lowerRightBodyFlapDeflection": "DBFLR",
    "leftWingFlapDeflection": "DWFL",
    "rightWingFlapDeflection": "DWFR",
    "rudderDeflection": "DRUD",
    "landingGearExtension": "DLG",
}

SIGNAL_NAME_TO_OUTPUT = {
    "referenceWingChord": "CBAR",
    "referenceWingSpan": "BSPAN",
    "referenceWingArea": "SWING",
    "vrsPositionOfMrc_X": "XRP",
    "totalCoefficientOfLift": "CL",
    "totalCoefficientOfDrag": "CD",
    "aeroBodyForceCoefficient_Y": "CY",
    "aeroBodyMomentCoefficient_Roll": "CR",
    "aeroBodyMomentCoefficient_Pitch": "CM",
    "aeroBodyMomentCoefficient_Yaw": "CN",
}


def _split_floats(text: str) -> list[float]:
    return [float(tok) for tok in re.split(r"[\s,]+", text.strip()) if tok]


def _c_ident(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def _fmt_float(val: float) -> str:
    return f"{val:.17g}" if "." in f"{val:.17g}" or "e" in f"{val:.17g}" else f"{val:.1f}"


def _mathml_to_expr(node: ET.Element, lang: str, deps: set[str]) -> str:
    tag = node.tag.replace(MATH_NS, "")
    if tag == "math":
        return _mathml_to_expr(list(node)[0], lang, deps)
    if tag == "ci":
        name = node.text.strip()
        deps.add(name)
        return _c_ident(name)
    if tag == "cn":
        return _fmt_float(float(node.text.strip()))
    if tag == "apply":
        children = list(node)
        op = children[0].tag.replace(MATH_NS, "")
        args = children[1:]
        if op == "plus":
            return "(" + " + ".join(_mathml_to_expr(a, lang, deps) for a in args) + ")"
        if op == "minus":
            if len(args) == 1:
                return f"(-{_mathml_to_expr(args[0], lang, deps)})"
            return "(" + " - ".join(_mathml_to_expr(a, lang, deps) for a in args) + ")"
        if op == "times":
            return "(" + " * ".join(_mathml_to_expr(a, lang, deps) for a in args) + ")"
        if op == "divide":
            return f"({_mathml_to_expr(args[0], lang, deps)} / {_mathml_to_expr(args[1], lang, deps)})"
        if op == "abs":
            fn = "fabs" if lang == "c" else "abs"
            return f"{fn}({_mathml_to_expr(args[0], lang, deps)})"
        if op == "lt":
            return f"({_mathml_to_expr(args[0], lang, deps)} < {_mathml_to_expr(args[1], lang, deps)})"
        if op == "gt":
            return f"({_mathml_to_expr(args[0], lang, deps)} > {_mathml_to_expr(args[1], lang, deps)})"
        if op == "piecewise":
            pieces = []
            otherwise = "0.0"
            for ch in list(children[0]):
                ctag = ch.tag.replace(MATH_NS, "")
                if ctag == "piece":
                    val_e = _mathml_to_expr(ch[0], lang, deps)
                    cond_e = _mathml_to_expr(ch[1], lang, deps)
                    pieces.append((cond_e, val_e))
                elif ctag == "otherwise":
                    otherwise = _mathml_to_expr(ch[0], lang, deps)
            expr = otherwise
            for cond_e, val_e in reversed(pieces):
                if lang == "c":
                    expr = f"(({cond_e}) ? ({val_e}) : ({expr}))"
                else:
                    expr = f"(if {cond_e} then {val_e} else {expr})"
            return expr
        raise ValueError(f"Unsupported MathML op: {op}")
    raise ValueError(f"Unsupported MathML tag: {tag}")


@dataclass
class TableDef:
    tid: str
    bp_ids: list[str]
    data: list[float]


@dataclass
class FuncDef:
    out_var: str
    table_id: str
    in_vars: list[str]
    bounds: list[tuple[float, float]]


def parse_dml(path: Path):
    tree = ET.parse(path)
    root = tree.getroot()

    bps: dict[str, list[float]] = {}
    for bp in root.findall("d:breakpointDef", NS):
        bps[bp.attrib["bpID"]] = _split_floats(bp.find("d:bpVals", NS).text)

    tables: dict[str, TableDef] = {}
    for gt in root.findall("d:griddedTableDef", NS):
        gt_id = gt.attrib["gtID"]
        bp_ids = [r.attrib["bpID"] for r in gt.findall("d:breakpointRefs/d:bpRef", NS)]
        data = _split_floats(gt.find("d:dataTable", NS).text)
        tables[gt_id] = TableDef(gt_id, bp_ids, data)

    funcs: dict[str, FuncDef] = {}
    for fn in root.findall("d:function", NS):
        dep_var = fn.find("d:dependentVarRef", NS).attrib["varID"]
        in_refs = fn.findall("d:independentVarRef", NS)
        in_vars = [r.attrib["varID"] for r in in_refs]
        bounds = [(float(r.attrib["min"]), float(r.attrib["max"])) for r in in_refs]
        defn = fn.find("d:functionDefn", NS)
        ref_el = defn.find("d:griddedTableRef", NS)
        if ref_el is not None:
            tid = ref_el.attrib["gtID"]
        else:
            gt = defn.find("d:griddedTable", NS)
            tid = f"inline_{dep_var}"
            bp_ids = [r.attrib["bpID"] for r in gt.findall("d:breakpointRefs/d:bpRef", NS)]
            data = _split_floats(gt.find("d:dataTable", NS).text)
            tables[tid] = TableDef(tid, bp_ids, data)
        expected = 1
        for b in tables[tid].bp_ids:
            expected *= len(bps[b])
        if len(tables[tid].data) != expected:
            raise ValueError(f"Table {tid}: expected {expected} vals, got {len(tables[tid].data)}")
        funcs[dep_var] = FuncDef(dep_var, tid, in_vars, bounds)

    constants: dict[str, float] = {}
    calcs: dict[str, ET.Element] = {}
    for v in root.findall("d:variableDef", NS):
        vid = v.attrib["varID"]
        c_el = v.find("d:calculation/m:math", NS)
        if c_el is not None:
            calcs[vid] = c_el
        elif v.find("d:isInput", NS) is None and vid not in funcs:
            constants[vid] = float(v.attrib["initialValue"])

    # Validate DAG ordering (respect document order, verify via topological sort)
    deps_map: dict[str, set[str]] = {}
    for vid, fn in funcs.items():
        deps_map[vid] = set(fn.in_vars)
    for vid, c_el in calcs.items():
        d: set[str] = set()
        _mathml_to_expr(c_el, "c", d)
        deps_map[vid] = d

    order: list[str] = []
    visited: set[str] = set(INPUT_ORDER) | set(constants.keys())
    visiting: set[str] = set()

    def visit(vid: str) -> None:
        if vid in visited:
            return
        if vid in visiting:
            raise RuntimeError(f"Cycle detected at {vid}")
        visiting.add(vid)
        for dep in sorted(deps_map.get(vid, ())):
            if dep not in visited:
                visit(dep)
        visiting.remove(vid)
        visited.add(vid)
        order.append(vid)

    for out_v in OUTPUT_ORDER:
        visit(out_v)

    # Extract 24 staticShots
    shots = []
    for idx, sh in enumerate(root.findall("d:checkData/d:staticShot", NS)):
        inp: dict[str, float] = {}
        for sig in sh.findall("d:checkInputs/d:signal", NS):
            sname = sig.find("d:signalName", NS).text.strip()
            sval = float(sig.find("d:signalValue", NS).text.strip())
            inp[SIGNAL_NAME_TO_INPUT[sname]] = sval
        out: dict[str, float] = {}
        tols: dict[str, float] = {}
        for sig in sh.findall("d:checkOutputs/d:signal", NS):
            sname = sig.find("d:signalName", NS).text.strip()
            sval = float(sig.find("d:signalValue", NS).text.strip())
            tol_el = sig.find("d:tol", NS)
            key = SIGNAL_NAME_TO_OUTPUT[sname]
            out[key] = sval
            tols[key] = float(tol_el.text.strip()) if tol_el is not None else 1e-6
        shots.append({"index": idx, "name": sh.attrib.get("name", f"shot_{idx}"), "inputs": inp, "outputs": out, "tol": tols})

    return bps, tables, funcs, constants, calcs, order, shots


def _format_array_c(vals: list[float], per_line: int = 8) -> str:
    lines = []
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(_fmt_float(v) for v in vals[i : i + per_line])
        lines.append(f"  {chunk}")
    return ",\n".join(lines)


def emit_c(bps, tables, funcs, constants, calcs, order) -> None:
    C_OUT_H.parent.mkdir(parents=True, exist_ok=True)
    header = """#ifndef HL20_AERO_H
#define HL20_AERO_H

#ifdef __cplusplus
extern "C" {
#endif

/* Reference geometry from NASA TM-107580 & HL20_aero.dml */
#define HL20_CBAR_FT   28.240
#define HL20_BSPAN_FT  13.890
#define HL20_SWING_FT2 286.45
#define HL20_XMRC_FRAC 0.5400

/*
 * Input order (16):
 *   0: ALP_UNLIM [deg]    8: DBFUL [deg]
 *   1: BETA      [deg]    9: DBFUR [deg]
 *   2: XMACH     [-]     10: DBFLL [deg]
 *   3: PB        [rad/s] 11: DBFLR [deg]
 *   4: QB        [rad/s] 12: DWFL  [deg]
 *   5: RB        [rad/s] 13: DWFR  [deg]
 *   6: VRW       [ft/s]  14: DRUD  [deg]
 *   7: H_rwy     [ft]    15: DLG   [deg]
 *
 * Output order (6):
 *   0: CL   (lift, stability/wind axis)
 *   1: CD   (drag, stability/wind axis)
 *   2: CY   (side force, body axis)
 *   3: CR   (rolling moment about MRC, body axis)
 *   4: CM   (pitching moment about MRC, body axis)
 *   5: CN   (yawing moment about MRC, body axis)
 */
void hl20_aero_eval(const double in[16], double out[6]);

#ifdef __cplusplus
}
#endif

#endif /* HL20_AERO_H */
"""
    C_OUT_H.write_text(header, encoding="utf-8")

    lines = [
        "/* Auto-generated by tools/gen_hl20_aero.py from reference/hl20/HL20_aero.dml. DO NOT EDIT. */",
        '#include "hl20_aero.h"',
        "#include <math.h>",
        "",
        "static double clamp_d(double x, double lo, double hi) {",
        "  if (x < lo) return lo;",
        "  if (x > hi) return hi;",
        "  return x;",
        "}",
        "",
        "static double interp1(double x, const double *bx, int nx, const double *tab) {",
        "  if (x <= bx[0]) return tab[0];",
        "  if (x >= bx[nx - 1]) return tab[nx - 1];",
        "  int i = 0;",
        "  while (i + 1 < nx - 1 && x > bx[i + 1]) i++;",
        "  double t = (x - bx[i]) / (bx[i + 1] - bx[i]);",
        "  return tab[i] + t * (tab[i + 1] - tab[i]);",
        "}",
        "",
        "static double interp2(",
        "    double x0, const double *b0, int n0,",
        "    double x1, const double *b1, int n1,",
        "    const double *tab) {",
        "  int i0 = 0, i1 = 0;",
        "  double t0, t1;",
        "  if (x0 <= b0[0]) { i0 = 0; t0 = 0.0; }",
        "  else if (x0 >= b0[n0 - 1]) { i0 = n0 - 2; t0 = 1.0; }",
        "  else {",
        "    while (i0 + 1 < n0 - 1 && x0 > b0[i0 + 1]) i0++;",
        "    t0 = (x0 - b0[i0]) / (b0[i0 + 1] - b0[i0]);",
        "  }",
        "  if (x1 <= b1[0]) { i1 = 0; t1 = 0.0; }",
        "  else if (x1 >= b1[n1 - 1]) { i1 = n1 - 2; t1 = 1.0; }",
        "  else {",
        "    while (i1 + 1 < n1 - 1 && x1 > b1[i1 + 1]) i1++;",
        "    t1 = (x1 - b1[i1]) / (b1[i1 + 1] - b1[i1]);",
        "  }",
        "  double v00 = tab[i0 * n1 + i1];",
        "  double v01 = tab[i0 * n1 + (i1 + 1)];",
        "  double v10 = tab[(i0 + 1) * n1 + i1];",
        "  double v11 = tab[(i0 + 1) * n1 + (i1 + 1)];",
        "  double v0 = v00 + t1 * (v01 - v00);",
        "  double v1 = v10 + t1 * (v11 - v10);",
        "  return v0 + t0 * (v1 - v0);",
        "}",
        "",
        "/* Breakpoint vectors */",
    ]
    for bid, vals in bps.items():
        cid = _c_ident(bid)
        lines.append(f"static const double BP_{cid}[{len(vals)}] = {{")
        lines.append(_format_array_c(vals))
        lines.append("};")
    lines.append("")
    lines.append("/* Gridded tables (row-major, last breakpoint varies fastest) */")
    for tid, td in tables.items():
        cid = _c_ident(tid)
        lines.append(f"static const double TAB_{cid}[{len(td.data)}] = {{")
        lines.append(_format_array_c(td.data))
        lines.append("};")
    lines.append("")
    lines.append("void hl20_aero_eval(const double in[16], double out[6]) {")
    for i, name in enumerate(INPUT_ORDER):
        lines.append(f"  const double {_c_ident(name)} = in[{i}];")
    for name, val in constants.items():
        lines.append(f"  const double {_c_ident(name)} = {_fmt_float(val)};")
        if name in ("SWING", "XRP"):
            lines.append(f"  (void){_c_ident(name)};")
    lines.append("")
    for vid in order:
        cvid = _c_ident(vid)
        if vid in funcs:
            fn = funcs[vid]
            td = tables[fn.table_id]
            ctid = _c_ident(fn.table_id)
            if len(td.bp_ids) == 1:
                b0 = _c_ident(td.bp_ids[0])
                lo0, hi0 = fn.bounds[0]
                x0 = f"clamp_d({_c_ident(fn.in_vars[0])}, {_fmt_float(lo0)}, {_fmt_float(hi0)})"
                lines.append(f"  const double {cvid} = interp1({x0}, BP_{b0}, {len(bps[td.bp_ids[0]])}, TAB_{ctid});")
            elif len(td.bp_ids) == 2:
                b0 = _c_ident(td.bp_ids[0])
                b1 = _c_ident(td.bp_ids[1])
                lo0, hi0 = fn.bounds[0]
                lo1, hi1 = fn.bounds[1]
                x0 = f"clamp_d({_c_ident(fn.in_vars[0])}, {_fmt_float(lo0)}, {_fmt_float(hi0)})"
                x1 = f"clamp_d({_c_ident(fn.in_vars[1])}, {_fmt_float(lo1)}, {_fmt_float(hi1)})"
                lines.append(
                    f"  const double {cvid} = interp2("
                    f"{x0}, BP_{b0}, {len(bps[td.bp_ids[0]])}, "
                    f"{x1}, BP_{b1}, {len(bps[td.bp_ids[1]])}, "
                    f"TAB_{ctid});"
                )
            else:
                raise ValueError(f"Unsupported table dim {len(td.bp_ids)} for {vid}")
        elif vid in calcs:
            deps: set[str] = set()
            expr = _mathml_to_expr(calcs[vid], "c", deps)
            lines.append(f"  const double {cvid} = {expr};")
        else:
            raise KeyError(f"Unhandled variable {vid}")
    lines.append("")
    for i, name in enumerate(OUTPUT_ORDER):
        lines.append(f"  out[{i}] = {_c_ident(name)};")
    lines.append("}")
    lines.append("")
    C_OUT_C.write_text("\n".join(lines), encoding="utf-8")


def emit_modelica(bps, tables, funcs, constants, calcs, order) -> None:
    """Emit compact Modelica package using array constants & interp1/interp2 algorithm functions."""
    MO_OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "within RocketModel.Generated;",
        'package HL20Aero "Auto-generated from reference/hl20/HL20_aero.dml (NASA TM-107580 v2.0)"',
        "  constant Real c_bar_ft = 28.240;",
        "  constant Real b_span_ft = 13.890;",
        "  constant Real S_ref_ft2 = 286.45;",
        "  constant Real x_mrc_frac = 0.5400;",
        "  constant Real x_cg_frac = 0.5550;",
        "  constant Real mass_kg = 8663.61433598295;",
        "  constant Real Ixx_kg_m2 = 10184.90442786548;",
        "  constant Real Iyy_kg_m2 = 45547.347156245066;",
        "  constant Real Izz_kg_m2 = 48326.77495028444;",
        "",
        "  function clampReal",
        "    input Real x;",
        "    input Real lo;",
        "    input Real hi;",
        "    output Real y;",
        "  algorithm",
        "    y := if x < lo then lo else (if x > hi then hi else x);",
        "  end clampReal;",
        "",
        "  function interp1",
        "    input Real x;",
        "    input Real bx[:];",
        "    input Real tab[:];",
        "    output Real y;",
        "  protected",
        "    Integer n;",
        "    Integer i;",
        "    Real t;",
        "  algorithm",
        "    n := size(bx, 1);",
        "    if x <= bx[1] then",
        "      y := tab[1];",
        "    elseif x >= bx[n] then",
        "      y := tab[n];",
        "    else",
        "      i := 1;",
        "      while i < n - 1 and x > bx[i + 1] loop",
        "        i := i + 1;",
        "      end while;",
        "      t := (x - bx[i]) / (bx[i + 1] - bx[i]);",
        "      y := tab[i] + t * (tab[i + 1] - tab[i]);",
        "    end if;",
        "  end interp1;",
        "",
        "  function interp2",
        "    input Real x0;",
        "    input Real b0[:];",
        "    input Real x1;",
        "    input Real b1[:];",
        "    input Real tab[:];",
        "    output Real y;",
        "  protected",
        "    Integer n0;",
        "    Integer n1;",
        "    Integer i0;",
        "    Integer i1;",
        "    Real t0;",
        "    Real t1;",
        "    Real v00;",
        "    Real v01;",
        "    Real v10;",
        "    Real v11;",
        "  algorithm",
        "    n0 := size(b0, 1);",
        "    n1 := size(b1, 1);",
        "    if x0 <= b0[1] then",
        "      i0 := 1;",
        "      t0 := 0.0;",
        "    elseif x0 >= b0[n0] then",
        "      i0 := n0 - 1;",
        "      t0 := 1.0;",
        "    else",
        "      i0 := 1;",
        "      while i0 < n0 - 1 and x0 > b0[i0 + 1] loop",
        "        i0 := i0 + 1;",
        "      end while;",
        "      t0 := (x0 - b0[i0]) / (b0[i0 + 1] - b0[i0]);",
        "    end if;",
        "    if x1 <= b1[1] then",
        "      i1 := 1;",
        "      t1 := 0.0;",
        "    elseif x1 >= b1[n1] then",
        "      i1 := n1 - 1;",
        "      t1 := 1.0;",
        "    else",
        "      i1 := 1;",
        "      while i1 < n1 - 1 and x1 > b1[i1 + 1] loop",
        "        i1 := i1 + 1;",
        "      end while;",
        "      t1 := (x1 - b1[i1]) / (b1[i1 + 1] - b1[i1]);",
        "    end if;",
        "    v00 := tab[(i0 - 1) * n1 + i1];",
        "    v01 := tab[(i0 - 1) * n1 + i1 + 1];",
        "    v10 := tab[i0 * n1 + i1];",
        "    v11 := tab[i0 * n1 + i1 + 1];",
        "    y := (v00 + t1 * (v01 - v00)) + t0 * ((v10 + t1 * (v11 - v10)) - (v00 + t1 * (v01 - v00)));",
        "  end interp2;",
        "",
    ]
    for bid, vals in bps.items():
        cid = _c_ident(bid)
        body = ", ".join(_fmt_float(v) for v in vals)
        lines.append(f"  constant Real BP_{cid}[{len(vals)}] = {{{body}}};")
    lines.append("")
    for tid, td in tables.items():
        cid = _c_ident(tid)
        body = ", ".join(_fmt_float(v) for v in td.data)
        lines.append(f"  constant Real TAB_{cid}[{len(td.data)}] = {{{body}}};")
    lines.append("")
    lines.append('  function evalCoeffs "Return {CL, CD, CY, CR, CM, CN} from 16 DAVE-ML inputs"')
    for name in INPUT_ORDER:
        lines.append(f"    input Real {_c_ident(name)};")
    lines.append("    output Real out[6];")
    lines.append("  protected")
    for name in constants:
        lines.append(f"    Real {_c_ident(name)};")
    for vid in order:
        lines.append(f"    Real {_c_ident(vid)};")
    lines.append("  algorithm")
    for name, val in constants.items():
        lines.append(f"    {_c_ident(name)} := {_fmt_float(val)};")
    for vid in order:
        cvid = _c_ident(vid)
        if vid in funcs:
            fn = funcs[vid]
            td = tables[fn.table_id]
            ctid = _c_ident(fn.table_id)
            if len(td.bp_ids) == 1:
                b0 = _c_ident(td.bp_ids[0])
                lo0, hi0 = fn.bounds[0]
                x0 = f"clampReal({_c_ident(fn.in_vars[0])}, {_fmt_float(lo0)}, {_fmt_float(hi0)})"
                lines.append(f"    {cvid} := interp1({x0}, BP_{b0}, TAB_{ctid});")
            else:
                b0 = _c_ident(td.bp_ids[0])
                b1 = _c_ident(td.bp_ids[1])
                lo0, hi0 = fn.bounds[0]
                lo1, hi1 = fn.bounds[1]
                x0 = f"clampReal({_c_ident(fn.in_vars[0])}, {_fmt_float(lo0)}, {_fmt_float(hi0)})"
                x1 = f"clampReal({_c_ident(fn.in_vars[1])}, {_fmt_float(lo1)}, {_fmt_float(hi1)})"
                lines.append(f"    {cvid} := interp2({x0}, BP_{b0}, {x1}, BP_{b1}, TAB_{ctid});")
        else:
            deps: set[str] = set()
            expr = _mathml_to_expr(calcs[vid], "mo", deps)
            lines.append(f"    {cvid} := {expr};")
    lines.append("    out := {CL, CD, CY, CR, CM, CN};")
    lines.append("  end evalCoeffs;")
    lines.append("end HL20Aero;")
    lines.append("")
    MO_OUT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-modelica", action="store_true", help="Also generate RocketModel/Generated/HL20Aero.mo")
    args = parser.parse_args()

    bps, tables, funcs, constants, calcs, order, shots = parse_dml(DML_PATH)
    emit_c(bps, tables, funcs, constants, calcs, order)
    SHOTS_JSON.write_text(json.dumps(shots, indent=2) + "\n", encoding="utf-8")
    print(f"[gen_hl20] {len(bps)} breakpoints, {len(tables)} tables, {len(funcs)} lookups, {len(calcs)} calcs, {len(order)} DAG nodes")
    print(f"[gen_hl20] wrote {C_OUT_H.relative_to(REPO_ROOT)} ({C_OUT_H.stat().st_size} B)")
    print(f"[gen_hl20] wrote {C_OUT_C.relative_to(REPO_ROOT)} ({C_OUT_C.stat().st_size} B)")
    print(f"[gen_hl20] wrote {SHOTS_JSON.relative_to(REPO_ROOT)} ({len(shots)} static shots)")
    if args.with_modelica:
        emit_modelica(bps, tables, funcs, constants, calcs, order)
        print(f"[gen_hl20] wrote {MO_OUT.relative_to(REPO_ROOT)} ({MO_OUT.stat().st_size} B)")


if __name__ == "__main__":
    main()
