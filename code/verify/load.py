"""Load the tableaux with 45 digits (inputs of the earlier papers and data/tableaux_cck.json, see paths.py)
and the printed coefficients of the appendix (paper/tables/t_coef.tex)."""
import json
import os
import re
import sys

import mpmath as mp

from rk_trees import Tableau

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import paths  # noqa: E402

ROOT = paths.ROOT
TOP = paths.TOP
TEX = os.path.join(ROOT, "paper", "tables", "t_coef.tex")
NEW = os.path.join(ROOT, "data", "tableaux_cck.json")      # tableaux computed in this paper


def _c(z):
    return mp.mpc(mp.mpf(z[0]), mp.mpf(z[1]))


def _from_entry(e):
    s = len(e["A"])
    A = [[_c(z) for z in row] + [mp.mpc(0)] * (s - len(row)) for row in e["A"]]
    levels = []
    for (m, p), b in zip(e["levels"], e["b"]):
        bb = [_c(z) for z in b]
        assert len(bb) == m, (m, len(bb))
        levels.append((m, p, bb))
    return Tableau(A, levels)


def load_json(name):
    if os.path.exists(NEW):
        dn = json.load(open(NEW, encoding="utf-8"))
        if name in dn:
            return _from_entry(dn[name])
    d56 = json.load(open(paths.inp("tableaux_56.json"), encoding="utf-8"))
    if name in d56:
        return _from_entry(d56[name])
    d78 = json.load(open(paths.inp("tableaux_78.json"), encoding="utf-8"))
    return _from_entry(d78[name])


def _num(s):
    s = s.replace(" ", "")
    m = re.fullmatch(r"([+-][0-9.eE+-]+?)(?:([+-][0-9.eE+-]+)\\,\\mathrm\{i\})?", s)
    if m:
        re_, im_ = m.group(1), m.group(2) or "0"
        return mp.mpc(mp.mpf(re_), mp.mpf(im_))
    m = re.fullmatch(r"([+-][0-9.eE+-]+)\\,\\mathrm\{i\}", s)
    if m:
        return mp.mpc(0, mp.mpf(m.group(1)))
    raise ValueError(s)


def load_tex_blocks():
    """{title: {'a': {(i,j): z}, 'b': {p: {i: z}}, 'c': {i: z}}} from the printed appendix"""
    if not os.path.exists(TEX):
        return {}
    tex = open(TEX, encoding="utf-8").read()
    parts = re.split(r"\\subsection\*\{", tex)[1:]
    out = {}
    for p in parts:
        title = p[:p.index(":")].strip()
        p = p[:p.index("Lower levels")] if "Lower levels" in p else p
        d = {"a": {}, "b": {}, "c": {}}
        for m in re.finditer(r"a_\{(\d),?(\d)\}\s*&=\s*([^\\\n]+(?:\\,\\mathrm\{i\})?)", p):
            d["a"][(int(m.group(1)), int(m.group(2)))] = _num(m.group(3))
        for m in re.finditer(r"b\^\{\((\d)\)\}_\{?(\d)\}?\s*&=\s*([^\\\n]+(?:\\,\\mathrm\{i\})?)", p):
            d["b"].setdefault(int(m.group(1)), {})[int(m.group(2))] = _num(m.group(3))
        for m in re.finditer(r"c_\{?(\d)\}?\s*&=\s*([^\\\n]+(?:\\,\\mathrm\{i\})?)", p):
            d["c"][int(m.group(1))] = _num(m.group(2))
        out[title] = d
    return out
