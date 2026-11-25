"""All input files of this paper in one place.

In the published repository the inputs taken from the earlier papers are copied to ../inputs/; in the
working folder of the authors they are read from the folders of the order 5-6 and 7-8 papers (read-only).
"""
import os

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(CODE, ".."))
DATA = os.path.join(ROOT, "data")
INPUTS = os.path.join(ROOT, "inputs")
REPO = os.path.isdir(INPUTS)
TOP = os.path.abspath(os.path.join(ROOT, ".."))
_56 = os.path.join(TOP, "Paper order 5-6", "code")
_78 = os.path.join(TOP, "Paper order 7-8")

# name in inputs/  ->  location in the working folder
_OLD = {
    "tableaux_56.json": os.path.join(_56, "r1", "data", "merged", "tableaux.json"),
    "tableaux_78.json": os.path.join(_78, "data", "tableaux.json"),
    "rk_tableaux.json": os.path.join(TOP, "rk_tableaux.json"),
    "embedded_56.json": os.path.join(_56, "base", "data", "embedded.json"),
    "embedded_78.json": os.path.join(_78, "data", "embedded.json"),
    "rk6opt4.json": os.path.join(_56, "r1", "data", "real64_r1.json"),
    "measured_56.json": os.path.join(_56, "r1", "data", "merged", "measured.json"),
    "measured_78.json": os.path.join(_78, "data", "measured.json"),
    "front_E_CCK6.json": os.path.join(_56, "base", "data", "front_E.json"),
    "front_E_CCK7.json": os.path.join(_78, "data", "front_E_CCK7.json"),
    "references.json": os.path.join(_56, "base", "data", "references.json"),
    "bruss2d_ref.json": os.path.join(_56, "r1", "data", "bruss2d_ref.json"),
    "l96_reference.json": os.path.join(_78, "data", "l96_reference.json"),
}


def inp(name):
    """path of an input file taken from the earlier papers"""
    return os.path.join(INPUTS, name) if REPO else _OLD[name]
