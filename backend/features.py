"""Single source of truth for the 24 CKD input features (UCI CKD dataset)."""

def num(name, label, unit="", lo=None, hi=None, group="Blood & chemistry"):
    return dict(name=name, label=label, type="number", unit=unit, min=lo, max=hi, group=group)

def cat(name, label, options, group):
    return dict(name=name, label=label, type="select", options=options, group=group)

FEATURES = [
    num("age", "Age", "years", 1, 120, "Patient"),
    num("bp", "Blood pressure", "mm/Hg", 40, 250, "Patient"),
    cat("htn", "Hypertension", ["no", "yes"], "Patient"),
    cat("dm", "Diabetes mellitus", ["no", "yes"], "Patient"),
    cat("cad", "Coronary artery disease", ["no", "yes"], "Patient"),
    cat("appet", "Appetite", ["good", "poor"], "Patient"),
    cat("pe", "Pedal edema", ["no", "yes"], "Patient"),
    cat("ane", "Anemia", ["no", "yes"], "Patient"),
    num("sg", "Specific gravity", "", 1.0, 1.05, "Urine tests"),
    num("al", "Albumin", "0-5", 0, 5, "Urine tests"),
    num("su", "Sugar", "0-5", 0, 5, "Urine tests"),
    cat("rbc", "Red blood cells (urine)", ["normal", "abnormal"], "Urine tests"),
    cat("pc", "Pus cells", ["normal", "abnormal"], "Urine tests"),
    cat("pcc", "Pus cell clumps", ["notpresent", "present"], "Urine tests"),
    cat("ba", "Bacteria", ["notpresent", "present"], "Urine tests"),
    num("bgr", "Blood glucose random", "mgs/dl", 20, 800, "Blood & chemistry"),
    num("bu", "Blood urea", "mgs/dl", 1, 400, "Blood & chemistry"),
    num("sc", "Serum creatinine", "mgs/dl", 0.1, 80, "Blood & chemistry"),
    num("sod", "Sodium", "mEq/L", 90, 170, "Blood & chemistry"),
    num("pot", "Potassium", "mEq/L", 2, 50, "Blood & chemistry"),
    num("hemo", "Hemoglobin", "gms", 3, 20, "Blood & chemistry"),
    num("pcv", "Packed cell volume", "", 5, 60, "Blood & chemistry"),
    num("wc", "White blood cell count", "cells/cumm", 1000, 30000, "Blood & chemistry"),
    num("rc", "Red blood cell count", "millions/cmm", 1.5, 8, "Blood & chemistry"),
]

FEATURE_NAMES = [f["name"] for f in FEATURES]
NUMERIC = [f["name"] for f in FEATURES if f["type"] == "number"]
# category text -> number (index in options list, so "yes"/"abnormal"/"present"/"poor" = 1)
CATEGORY_MAPS = {f["name"]: {o: i for i, o in enumerate(f["options"])}
                 for f in FEATURES if f["type"] == "select"}
