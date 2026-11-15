"""DRAFT phoneme transcriptions per Roman word (Stage 3 step 6). Only used to create data/metadata/lexicon.csv the first
time; after that lexicon.csv is the source of truth and is edited / approved by Mahnoor (`ramz label encode`).

Notation: ASCII tokens, one per phoneme, space-separated (no Urdu typed here, hard rule 15):
  vowels      a = short a (schwa), aa = long a, i = short i, ii = long i, u = short u, uu = long u, e = long e, E = long ae
              (as in baitho), o = long o, O = long au; a trailing "~" marks a NASALISED vowel (e.g. aa~)
  stops       p b; t d = DENTAL; T D = RETROFLEX; k g; q = uvular
  affricates  c = ch (tsh), j = j (dzh)
  aspirated   ph th Th kh ch = aspirated voiceless; bh dh Dh gh jh = breathy-voiced
  fricatives  f v s z sh x (kh of khana) G (gh of ghalat) h
  nasals      m n N (velar ng, e.g. n before k)
  others      r R (retroflex flap) l y w
A note marks every transcription a human should check.
"""

PHONEMES = {
    "a": "short a (schwa)", "aa": "long a", "i": "short i", "ii": "long i", "u": "short u", "uu": "long u",
    "e": "long e", "E": "long ae (as in baitho)", "o": "long o", "O": "long au",
    "p": "p", "b": "b", "t": "dental t", "d": "dental d", "T": "retroflex t", "D": "retroflex d", "k": "k", "g": "g",
    "q": "uvular q", "c": "ch (tsh)", "j": "j (dzh)", "ph": "aspirated p", "th": "aspirated dental t",
    "Th": "aspirated retroflex t", "kh": "aspirated k", "ch": "aspirated ch", "bh": "breathy b", "dh": "breathy dental d",
    "Dh": "breathy retroflex d", "gh": "breathy g", "jh": "breathy j", "f": "f", "v": "v", "s": "s", "z": "z", "sh": "sh",
    "x": "velar fricative", "G": "voiced velar fricative", "h": "h", "m": "m", "n": "n", "N": "velar nasal (ng)",
    "r": "r", "R": "retroflex flap", "l": "l", "y": "y", "w": "w",
}
NASAL_SUFFIX = "~"

# roman word -> (draft phonemes, note for the reviewer; "" = confident)
DRAFT = {
    "darwaza": ("d a r w aa z aa", ""),
    "kholo": ("kh o l o", ""),
    "khol": ("kh o l", ""),
    "band": ("b a n d", ""),
    "karo": ("k a r o", ""),
    "kar": ("k a r", ""),
    "karam": ("k a r a m", "PROVISIONAL until P31/P32/P36 are recorded and listened to (barah-e karam?)"),
    "khirki": ("kh i R k ii", "middle consonant: retroflex flap R (as written), not a plain r"),
    "light": ("l aa i T", "English loanword: the t is RETROFLEX (T), the vowel a diphthong written aa + i; check both"),
    "jalao": ("j a l aa o", ""),
    "chalao": ("c a l aa o", ""),
    "pankha": ("p a N kh aa", "n before kh: pronounced as velar N (ng); aspirated kh"),
    "pani": ("p aa n ii", ""),
    "lao": ("l aa o", ""),
    "kitab": ("k i t aa b", ""),
    "rakho": ("r a kh o", ""),
    "rakh": ("r a kh", ""),
    "phone": ("f o n", "English loanword: f, not aspirated ph"),
    "yahan": ("y a h aa~", "final vowel NASALISED (aa~); the h is often breathy or dropped in fast speech"),
    "wahan": ("w a h aa~", "final vowel NASALISED (aa~); the h is often breathy or dropped in fast speech"),
    "aao": ("aa o", "two vowels; some speakers insert a glide (aa w o)"),
    "jao": ("j aa o", ""),
    "ja": ("j aa", ""),
    "andar": ("a n d a r", ""),
    "bahar": ("b aa h a r", "middle h: full h or only breathiness on the vowels"),
    "baitho": ("b E Th o", "ai = long ae (E); retroflex ASPIRATED Th"),
    "baith": ("b E Th", "ai = long ae (E); retroflex ASPIRATED Th"),
    "dayen": ("d aa e~", "NASALISED final vowel (e~); some speakers insert y (d aa y e~)"),
    "bayen": ("b aa e~", "NASALISED final vowel (e~); some speakers insert y (b aa y e~)"),
    "muro": ("m u R o", "retroflex flap R"),
    "ooper": ("uu p a r", ""),
    "dekho": ("d e kh o", ""),
    "neeche": ("n ii c e", ""),
    "aahista": ("aa h i s t aa", "dental t; h after the long vowel may be only breathiness"),
    "bolo": ("b o l o", ""),
    "jaldi": ("j a l d ii", ""),
    "dobara": ("d o b aa r aa", ""),
    "zara": ("z a r aa", ""),
    "ruko": ("r u k o", ""),
    "madad": ("m a d a d", ""),
    "mujhe": ("m u jh e", "jh = BREATHY-VOICED (aspirated) j: the aspiration contrast tagged in phrases.csv"),
    "suno": ("s u n o", ""),
    "barah": ("b a r aa h", "final h often silent or only breathiness; barah karam may be pronounced with the izafat vowel (barah-e karam), not drafted; PROVISIONAL until P31/P32/P36 are recorded and listened to"),
    "intezar": ("i n t i z aa r", "short vowels are not written: i / e in the first two syllables is a guess"),
    "woh": ("w o", "final h is silent; the vowel may be o or O"),
    "abhi": ("a bh ii", "breathy bh"),
    "ki": ("k ii", ""),
    "ke": ("k e", ""),
    "botal": ("b o t a l", "dental t"),
    "pehle": ("p E h l e", "e before h is pronounced as long ae (E); the h may be only breathiness"),
    "mez": ("m e z", ""),
    "par": ("p a r", ""),
    "do": ("d o", ""),
}
