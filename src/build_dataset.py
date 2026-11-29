"""Build data/dataset.csv from outputs/analysis/*.txt.

Hand-written maqam estimates and notes already in dataset.csv are kept;
every other column is re-read from the analysis text. Also prints summary stats.

Usage: python src/build_dataset.py
"""
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AN = ROOT / "outputs" / "analysis"
CSV = ROOT / "data" / "dataset.csv"
PCS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
RECITERS = [  # added 25 Nov: reciters of data/links_new.txt (matched first: more specific names)
            ("ملا علي الوائلي", "Mulla Ali Al-Waeli"), ("ملا  علي الوائلي", "Mulla Ali Al-Waeli"), ("Ali Al-Wa", "Mulla Ali Al-Waeli"),
            ("حسين الأكرف", "Husain Al-Akraf"), ("حسين الاكرف", "Husain Al-Akraf"), ("الحلواجي", "Abather Al-Halwachi"),
            ("الحلفي", "Mohammed Al-Halfi"), ("Al-Halfi", "Mohammed Al-Halfi"), ("صالح الدرازي", "Saleh Al-Durazi"),
            ("علي الدلفي", "Ali Al-Delfi"), ("فاقد الموسوي", "Sayed Faqid Al-Musawi"), ("بوجبارة", "Mohammed Bojbara"),
            ("احمد السعدي", "Ahmed Al-Saidi"), ("أحمد السعدي", "Ahmed Al-Saidi"), ("نزار القطري", "Nazar Al-Qatari"), ("Nazar Al Qatari", "Nazar Al-Qatari"),
            ("جليل الكربلائي", "Jalil Al-Karbalai"), ("مهدي سهوان", "Mahdi Sahwan"), ("احمد الساعدي", "Ahmed Al-Saadi"),
            ("الحجيرات", "Mohammad Al-Hojairat"), ("خير الدين", "Hussein Kheir Eddine"), ("الخيكاني", "Ali Salman Al-Khaykani"),
            ("الخيگاني", "Ali Salman Al-Khaykani"), ("علي الربيعي", "Ali Al-Rubaie"), ("علي_الربيعي", "Ali Al-Rubaie"),
            ("زلزال وادي كربلاء", "Nazar Al-Qatari"), ("من طب عباس الميدانه", "Nazar Al-Qatari"), ("هلي الدمع يا عين", "Mahdi Sahwan"),
            ("الفريجي", "Haidar Al-Frijiy"), ("القشعمي", "Jaafar Al-Kashaami"),
            ("حسين العبادي", "Hussein Al-Abadi"), ("عادل الكناني", "Adel Al-Kinani"), ("المحمداوي", "Sajad Al-Muhmadawi"),
            ("علي الربيعي", "Ali Al-Rubaie"), ("علي حيدر الربيعي", "Ali Al-Rubaie"), ("المقداد", "Hussein Al-Miqdad"), ("mokdad", "Hussein Al-Miqdad"), ("Mokdad", "Hussein Al-Miqdad"),
            ("باسم الكربلائي", "Basim Karbalaei"), ("باسم الكربلائى", "Basim Karbalaei"), ("Basim Karbalaei", "Basim Karbalaei"), ("محمد الجنامي", "Mohammed Al-Janami"),
            ("هادي حبس", "Hadi Habs"), ("علي الساعدي", "Ali Al-Saedi"),
            ("مسلم الوائلي", "Muslim Al-Waeli"), ("بوحمد", "Ali Bouhamad"),
            ("خضر عباس", "Khudair Abbas"), ("السوداني", "Mustafa Al-Sudani"), ("علي سعيد الوائلي", "Ali Saeed Al-Waeli"), ("علي_سعيد_الوائلي", "Ali Saeed Al-Waeli"),
            ("قحطان البديري", "Qahtan Al-Budairi"), ("حيدر البياتي", "Haidar Al-Bayati"), ("عمار الكناني", "Ammar Al-Kinani"), ("اللواتي", "Hassan Al-Lawati"), ("خضر_عباس", "Khudair Abbas"),
            ("سلام الحسيني", "Sayyed Salam Al-Husseini"), ("الخاقاني", "Mohammad Baqir Al-Khaqani"),
            ("مرتضى حرب", "Murtadha Harb"), ("حسين فيصل", "Hussain Faisal"),
            ("اسمع يعباس", "Haidar Al-Bayati"), ("أيها الراجي نجاة", "own production")]
nf = lambda t: unicodedata.normalize("NFC", t)


def g(pat, text, cast=str, default=None):
    m = re.search(pat, text)
    return cast(m.group(1)) if m else default


def pc24(name):
    """'C#+' -> position in semitones (C=0, quarter-tone = +0.5)."""
    return PCS.index(name.rstrip("+")) + (0.5 if name.endswith("+") else 0)


def scale_hint(tonic, top):
    """Rough maqam family from the 2nd and 3rd degrees above the tonic guess."""
    rel = Counter()
    for name, w in top:
        rel[(pc24(name) - pc24(tonic)) % 12] += w
    second = max((1, 1.5, 2), key=lambda k: rel[k])
    third = max((3, 3.5, 4), key=lambda k: rel[k])
    if rel[second] == 0 or rel[third] == 0:
        return "unclear"
    table = {(1.5, 3): "Bayati-type", (1.5, 3.5): "Bayati/Rast-type", (1, 3): "Kurd-type",
             (1, 4): "Hijaz-type", (1, 3.5): "Hijaz/Saba-type", (2, 3): "Nahawand-type",
             (2, 3.5): "Rast-type", (2, 4): "Ajam (major)-type", (1.5, 4): "unclear"}
    return table[(second, third)]


def tempo_ok(a, b):
    if not a or not b:
        return False
    return any(abs(a / b - r) < 0.05 * r for r in (0.5, 1, 2)) and 60 <= b <= 160


def parse(p):
    t = p.read_text(errors="ignore")
    name = nf(p.stem)
    top = [(m[0], int(m[1])) for m in re.findall(r"([A-G][b#]?\+?) (\d+)%", g(r"Top pitch classes: (.*)", t, default=""))]
    tonic = g(r"tonic guess\): (\S+)", t)
    chords = re.findall(r"([A-G][b#]?m?) (\d+)%", g(r"top chords: (.*)", t, default=""))
    roots = re.findall(r"([A-G][b#]?) (\d+)", g(r"top roots: (.*)", t, default=""))
    fit = g(r"PADS\s+fit ([\d.]+)", t, float)
    pads_active = g(r"active (\d+)% of segments", t, int)
    bass_share = g(r"bass (\d+)%", t, int, 0)
    top_chord_root = chords[0][0].rstrip("m") if chords else None
    bass_root = roots[0][0] if roots else None
    agree = sum(x == (tonic or "").rstrip("+") for x in (top_chord_root, bass_root if bass_share >= 5 else None))
    bj = ROOT / "data" / "beats" / (p.stem + ".json")
    beat = json.loads(bj.read_text()) if bj.exists() else {}
    usable = "yes" if fit and fit >= 0.75 and (pads_active or 0) >= 80 else "maybe" if fit and fit >= 0.68 else "no"
    return {
        "file": name + ".mp3",
        "reciter": next((en for ar, en in RECITERS if nf(ar) in name), "UNKNOWN"),
        "setting": "majlis" if "مجلس" in name else "studio",
        "duration_min": g(r"Duration analysed: ([\d.]+)", t, float),
        "voiced_pct": g(r"Voiced frames: (\d+)", t, int),
        "tonic_estimate": tonic,
        "tonic_confirmed_by": {0: "none", 1: "pads or bass", 2: "pads and bass"}[agree],
        "scale_hint_auto": scale_hint(tonic, top) if tonic and top else "unclear",
        "quarter_tone_share": round(g(r"quarter-tone bins: (\d+)", t, int, 0) / 100, 2),
        "vocals_share": round(g(r"vocals (\d+)%", t, int, 0) / 100, 2),
        "drums_share": round(g(r"drums (\d+)%", t, int, 0) / 100, 2),
        "bass_share": round(bass_share / 100, 2),
        "pads_share": round(g(r"other (\d+)%", t, int, 0) / 100, 2),
        "pads_chord_fit": fit if fit is not None else 0.0,  # no pads at all -> no chord fit
        "pads_active_pct": pads_active,
        "chord_change_pct": g(r"chord changes (\d+)%", t, int),
        "main_chords_detected": " ".join(c for c, w in chords if int(w) >= 5),
        "top_chord_pct": int(chords[0][1]) if chords else None,
        "bass_roots": " ".join(r for r, _ in roots[:3]) if bass_share >= 5 else "",
        "tempo": beat.get("tempo"), "tempo_min": beat.get("tempo_min"), "tempo_max": beat.get("tempo_max"),
        "beat_stability": beat.get("stability"),
        "tempo_reliable": "yes" if beat.get("reliable") else "no",
        "chord_labels_usable": usable,
        "maqam_estimate": "", "notes": "",
    }


if __name__ == "__main__":
    old = {}
    if CSV.exists():
        for r in csv.DictReader(CSV.open(encoding="utf-8")):
            old[nf(r["file"])] = r
    rows = [parse(p) for p in sorted(AN.glob("*.txt"))]
    for r in rows:
        o = old.get(r["file"])
        if o:
            r["maqam_estimate"] = o.get("maqam_estimate", "")
            r["notes"] = o.get("notes", "")
            if o.get("maqam_estimate"):  # hand-checked row: keep the hand verdicts
                r["chord_labels_usable"] = o["chord_labels_usable"]
                r["tonic_estimate"] = o["tonic_estimate"]
                r["tonic_confirmed_by"] = "hand"
                r["scale_hint_auto"] = ""
        if not r["notes"]:
            n = []
            if r["pads_share"] <= 0.04 and r["pads_chord_fit"] < 0.65:
                n.append("no chord instruments: voice + percussion only")
            if r["tempo_reliable"] == "no":
                n.append("beats uncertain")
            if r["duration_min"] > 25:
                n.append("long: split")
            r["notes"] = "; ".join(n)
    with CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows, ensure_ascii=False))
