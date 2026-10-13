"""Phrase grammar for Ramz (report Table 5.2). Prefix words x continuation phrases."""
from itertools import product

TEMPLATES = {
    "G1":  (["darwaza", "khirki"], ["kholo", "band karo"]),
    "G2":  (["light", "pankha"], ["jalao", "chalao", "band karo"]),
    "G3":  (["pani", "kitab", "phone"], ["lao", "rakho"]),
    "G4":  (["yahan", "wahan", "andar", "bahar"], ["aao", "jao", "baitho", "ruko"]),
    "G5":  (["dayen", "bayen"], ["muro", "dekho"]),
    "G6":  (["ooper", "neeche"], ["dekho", "aao", "jao"]),
    "G7":  (["aahista", "jaldi", "dobara"], ["bolo", "aao", "jao"]),
    "G8":  (["zara"], ["ruko", "suno", "dekho"]),
    "G9":  (["mujhe"], ["suno", "dekho"]),
    "G10": (["madad"], ["karo"]),
    "G11": (["barah karam darwaza"], ["khol do"]),
    "G12": (["barah karam khirki"], ["band karo"]),
    "G13": (["zara yahan baith kar"], ["intezar karo"]),
    "G14": (["mujhe woh kitab abhi"], ["do"]),
    "G15": (["pani ki botal yahan"], ["rakho"]),
    "G16": (["barah karam aahista aahista"], ["bolo"]),
    "G17": (["light band"], ["kar ke aao"]),
    "G18": (["pehle darwaza"], ["band kar do"]),
    "G19": (["phone mez par"], ["rakh do"]),
    "G20": (["bahar ja kar darwaza"], ["band karo"]),
}

def all_phrases():
    out = []
    for gid, (prefixes, conts) in TEMPLATES.items():
        for p, c in product(prefixes, conts):
            out.append((gid, f"{p} {c}"))
    return out

def vocabulary():
    return sorted({w for _, ph in all_phrases() for w in ph.split()})

if __name__ == "__main__":
    ph = all_phrases()
    print("permitted phrases:", len(ph))
    print("distinct words   :", len(vocabulary()))
    print("unique phrases   :", len({p for _, p in ph}))