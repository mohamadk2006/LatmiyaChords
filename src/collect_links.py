"""Collect many more latmiya links (26 Nov): metadata only (yt-dlp --flat-playlist), nothing is downloaded.

For each reciter channel, lists up to MAX uploads, keeps 2.5-25 minute videos whose titles do not look like
lectures / live streams / clips, drops videos already downloaded or already listed, and writes:
  data/links_more/raw/<reciter>.tsv      every listed upload (id, seconds, title)
  data/links_more/links_more.tsv         kept links: url, reciter, side, minutes, title
  data/links_more/part<N>.txt            the same URLs in parts of PART for download_new.sh-style runs
`side` says where a reciter sits in the frozen split: train, or val / test (keep those apart).
Usage: python src/collect_links.py [MAX]
"""
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from build_dataset import RECITERS, nf
OUT = ROOT / "data" / "links_more"
MAX = int(sys.argv[1]) if len(sys.argv) > 1 else 400
PART = 250
MIN_S, MAX_S = 150, 1500
SKIP = ["بث مباشر", "مباشر", "live", "Live", "LIVE", "محاضرة", "دعاء", "زيارة", "#shorts", "shorts", "ستوري",
        "حالات", "مقابلة", "لقاء", "برنامج", "خطبة", "تلاوة", "قرآن", "حوار", "بودكاست", "podcast", "ريلز"]

CH = {
    "Basim Karbalaei": "https://www.youtube.com/channel/UCLlMiPx_v5jFahvImDu_EFQ/videos",
    "Mohammed Al-Janami": "https://www.youtube.com/channel/UCDyoBTio1MI9fOrApobaRKg/videos",
    "Hadi Habs": "https://www.youtube.com/channel/UCqP8i7KSa27l0Qfu1ALvtDA/videos",
    "Ali Al-Saedi": "https://www.youtube.com/channel/UCuKCDK2B1PTt8J7-PTB-sYQ/videos",
    "Muslim Al-Waeli": "https://www.youtube.com/channel/UC3B0rKVU3XWMjug0yROw6GQ/videos",
    "Ali Bouhamad": "https://www.youtube.com/channel/UCoUCJM_34vXTMFLTzcuxFrw/videos",
    "Khudair Abbas": "https://www.youtube.com/channel/UCWUPGzXhoHtXWgycAZ6AuAQ/videos",
    "Mustafa Al-Sudani": "https://www.youtube.com/channel/UCsIjGY8AApvnm_SwxRUuD_g/videos",
    "Haidar Al-Bayati": "https://www.youtube.com/channel/UC-dHwBNLPU0b9idbhmaQP2A/videos",
    "Ammar Al-Kinani": "https://www.youtube.com/channel/UCbhwf5SwLcf6f3h0IbfZMnQ/videos",
    "Sayyed Salam Al-Husseini": "https://www.youtube.com/channel/UChA06_EmzEWjCtvZi-NYOmg/videos",
    "Mohammad Baqir Al-Khaqani": "https://www.youtube.com/channel/UC1tc7PapZl85wvxStwhJoDQ/videos",
    "Murtadha Harb": "https://www.youtube.com/channel/UCxo2RHnwrKjYHPB9HoKR5Aw/videos",
    "Hussain Faisal": "https://www.youtube.com/channel/UCoh6UUUq_vhX403HSCKgCHA/videos",
    "Abather Al-Halwachi": "https://www.youtube.com/@AlhalwachiCH/videos",
    "Adel Al-Kinani": "https://www.youtube.com/@adel_alkenany/videos",
    "Ahmed Al-Saadi": "https://www.youtube.com/@Ahmed_Alsaadi/videos",
    "Ahmed Al-Saidi": "https://www.youtube.com/@ahmed-alsaidi/videos",
    "Ali Al-Delfi": "https://www.youtube.com/channel/UC-07FccxvQ56GrIwGRGzbyA/videos",
    "Ali Al-Rubaie": "https://www.youtube.com/@5crie/videos",
    "Ali Salman Al-Khaykani": "https://www.youtube.com/@Ali_salmeh1/videos",
    "Haidar Al-Frijiy": "https://www.youtube.com/channel/UCr4K6ATU09JxtuKDGmL2lpA/videos",
    "Husain Al-Akraf": "https://www.youtube.com/@Husainalakraf/videos",
    "Hussein Al-Abadi": "https://www.youtube.com/@HusseinAlAbadi/videos",
    "Hussein Al-Miqdad": "https://www.youtube.com/@HSEINELSHEIKH/videos",
    "Hussein Kheir Eddine": "https://www.youtube.com/@husseinkheirdine/videos",
    "Jaafar Al-Kashaami": "https://www.youtube.com/@JaafarAlKashaami/videos",
    "Jalil Al-Karbalai": "https://www.youtube.com/@mollajalilalkarbalai/videos",
    "Mahdi Sahwan": "https://www.youtube.com/@mahdisahwanorg/videos",
    "Mohammad Al-Hojairat": "https://www.youtube.com/@mohammadalhojairat/videos",
    "Mohammed Al-Halfi": "https://www.youtube.com/channel/UCoBLItzr5FQM0eunR0rSNJQ/videos",
    "Mohammed Bojbara": "https://www.youtube.com/@mohammedbojbara/videos",
    "Mulla Ali Al-Waeli": "https://www.youtube.com/@ali_alwaelii/videos",
    "Nazar Al-Qatari": "https://www.youtube.com/@nazaralqatari/videos",
    "Sajad Al-Muhmadawi": "https://www.youtube.com/@sajadalmuhmadawi/videos",
    "Saleh Al-Durazi": "https://www.youtube.com/@salehaldurazi/videos",
    "Sayed Faqid Al-Musawi": "https://www.youtube.com/@SayedFaked/videos",
}


def listing(item):
    name, url = item
    raw = OUT / "raw" / f"{name}.tsv"
    if not raw.exists() or raw.stat().st_size == 0:
        r = subprocess.run([str(ROOT / ".venv/bin/yt-dlp"), "--flat-playlist", "--playlist-end", str(MAX),
                            "--print", "%(id)s\t%(duration)s\t%(title)s", url], capture_output=True, text=True)
        raw.write_text(r.stdout, encoding="utf-8")
    rows = [l.split("\t", 2) for l in raw.read_text(encoding="utf-8").splitlines() if l.count("\t") >= 2]
    return name, rows


if __name__ == "__main__":
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    split = json.loads((ROOT / "data" / "split.json").read_text())
    side = {t["reciter"]: k for k in ("val", "test") for t in split[k]}
    have = {l.split()[-1] for l in (ROOT / "data" / "downloaded.txt").read_text().splitlines() if l.strip()}
    for f in [ROOT / "data" / "links_new.txt"]:
        have |= {l.strip().rsplit("/", 1)[-1] for l in f.read_text().splitlines() if l.strip()}
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(listing, CH.items()))
    kept, seen, stats = [], set(have), {}
    for name, rows in res:
        n_ok = 0
        for vid, dur, title in rows:
            if vid in seen or dur in ("NA", "None") or not (MIN_S <= float(dur) <= MAX_S):
                continue
            if any(s in title for s in SKIP):
                continue
            # the title must name this channel's reciter (build_dataset.py finds the reciter from the title)
            if next((en for ar, en in RECITERS if nf(ar) in nf(title)), None) != name:
                continue
            seen.add(vid); n_ok += 1
            kept.append({"url": f"https://youtu.be/{vid}", "reciter": name, "side": side.get(name, "train"),
                         "minutes": round(float(dur) / 60, 1), "title": title})
        stats[name] = (len(rows), n_ok)
    # round-robin over reciters, so every part has a bit of everyone
    by = {}
    for k in kept:
        by.setdefault(k["reciter"], []).append(k)
    kept = [k for grp in __import__("itertools").zip_longest(*by.values()) for k in grp if k]
    with (OUT / "links_more.tsv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(kept[0]), delimiter="\t")
        w.writeheader(); w.writerows(kept)
    for p in OUT.glob("*.txt"):
        p.unlink()
    tr = [k for k in kept if k["side"] == "train"]
    for i in range(0, len(tr), PART):
        (OUT / f"part{i // PART + 1:02d}.txt").write_text("\n".join(k["url"] for k in tr[i:i + PART]) + "\n")
    for sd in ("val", "test"):   # reciters held out for validation / test: never mix into training
        (OUT / f"heldout_{sd}.txt").write_text("\n".join(k["url"] for k in kept if k["side"] == sd) + "\n")
    for name, (a, b) in sorted(stats.items(), key=lambda x: -x[1][1]):
        print(f"{name:28s} listed {a:4d}  kept {b:4d}  ({side.get(name, 'train')})")
    print("TOTAL kept", len(kept), "| train side", sum(k["side"] == "train" for k in kept),
          "| hours %.0f" % (sum(k["minutes"] for k in kept) / 60))
