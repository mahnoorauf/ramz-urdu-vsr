# Put the videos here

Drop your clips into this folder: `Models_Comparison/videos/` (mp4, mov, mkv, webm, avi, m4v). One clip = one phrase, one speaker.

Tell the script which phrase each clip says (ground truth, written by a human). Pick ONE way:

1. **Name the file** with the phrase id first: `P08_ali.mp4`, `P01-take2.mov`. Ids are in `data/metadata/phrases.csv` (P08 = pankha band karo).
2. **Or write `labels.csv`** in this folder, like `labels.example.csv`: columns `file,speaker,phrase_id`.

Sound is removed by the script before anything is sent, and a check confirms no audio track is left. Your original files are never changed.
Add `--save-muted` to also keep a muted copy in `videos/muted/` so you can see what was sent.

Nothing in this folder is committed to git (see `.gitignore` here). The clips show faces: do not copy them anywhere else.
