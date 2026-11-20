# Decision log

Every non-obvious choice in the Ramz pipeline. Format: Decision / Why / Alternatives / Effect on results / Say it (a plain answer for an evaluator) / Report impact (only when the choice differs from the report or proposal).

---

## D001. The specification follows the existing repository
- **Decision:** keep the repo layout that already existed (`src/preprocessing/`, `src/decoding/`, `src/demo/`, `data/metadata/`, `data/raw/Ramz-videos/`) and rewrite the spec's paths to match it, instead of moving code into a new `src/ramz/` tree.
- **Why:** working code, tests and a demo already depend on these paths; moving them would cost time and risk breaking them for no gain in results.
- **Alternatives:** restructure into the generic layout from the first handoff.
- **Effect on results:** none.
- **Say it:** "We kept the structure the team had already built and documented where every stage writes its outputs, so nothing working had to be rewritten."

## D002. Permanent hash-based clip IDs, readable names on top
- **Decision:** `clip_id` = first 12 hex characters of the raw file's SHA-256. All cached outputs (audio, landmarks, crops) are keyed by it. The readable `label_name` (`S01_P28_T1`, T = take) is used only for dataset copies and reports.
- **Why:** labels can be corrected later; if files were named by label, a correction would orphan or overwrite cached outputs. A content hash also detects duplicate uploads and proves which exact file was used.
- **Alternatives:** label-based names only (what `ingest.py` did); sequential numbers (not stable when files are added).
- **Effect on results:** prevents silent data mix-ups; no effect on accuracy otherwise.
- **Say it:** "Each video's ID is a fingerprint of its content, so it never changes even if we fix a label, and two copies of the same video are caught automatically."

## D003. Python 3.12 with NumPy 1.26, so pyarrow is pinned to 21
- **Decision:** Python 3.12.10, `numpy==1.26.4`, `mediapipe==0.10.21`, `pyarrow>=21,<22`. Exact versions are frozen in `requirements.lock.txt`.
- **Why:** mediapipe 0.10.21 requires NumPy below 2. pyarrow 26 (the newest) refused to import with NumPy 1.26 ("requires NumPy 2.0 or newer"); 21.0.0 is the newest that works, verified by a parquet write/read. Python 3.14 is also on the machine but was not used, because mediapipe is installed and tested on 3.12.
- **Alternatives:** NumPy 2 with a newer mediapipe (not verified on this machine); CSV instead of parquet (loses types, slower).
- **Effect on results:** none; reproducibility improves because every version is pinned.
- **Say it:** "Face tracking needs an older NumPy, so we pinned the other libraries to versions we tested together and froze the exact list."

## D004. ffmpeg 9.0.2 (Gyan full build via winget) for all decoding
- **Decision:** ffmpeg/ffprobe 9.0.2 installed with `winget install Gyan.FFmpeg`. All stages decode through ffmpeg (or PyAV) and pipe raw frames; no intermediate re-encoded videos.
- **Why:** ffmpeg reads every container and codec, applies rotation metadata and resamples variable frame rate correctly. Re-encoding to an intermediate file (what `ingest.py` does, CRF 16) compresses twice and loses fine lip detail.
- **Alternatives:** OpenCV `VideoCapture` alone (ignores some rotation tags and VFR timestamps).
- **Effect on results:** cleaner input frames; correct timing for variable-frame-rate phone videos.
- **Say it:** "We read every video directly with ffmpeg and never save a re-compressed copy, so the model sees the original quality."

## D005. No librosa
- **Decision:** audio is extracted by ffmpeg and analysed with NumPy/SciPy only.
- **Why:** audio is used only for speech start/end and QC (never as a model input); simple energy detection is enough, and librosa pulls in a large dependency chain.
- **Alternatives:** librosa, webrtcvad, a neural VAD.
- **Effect on results:** none on the model; fewer installation problems.
- **Say it:** "Audio only tells us when speech starts and stops, so a simple loudness measure is enough."

## D006. Random recording order: local Whisper large-v3 is the main labelling signal
- **Decision:** speakers read the phrases in random order, so the phrase of each clip is drafted from a local Whisper large-v3 transcript (faster-whisper, CPU int8, language Urdu), matched against `phrases.csv`, and confirmed by Mahnoor against the recording sheet. Whisper's text-matching tolerance (`norm_ur`, which drops ھ) is never used for the training text.
- **Why:** recording order says nothing about the phrase; listening to 141+ clips by hand is slow and error-prone. Everything runs locally, so no audio leaves the machine.
- **Alternatives:** label by hand only; Whisper small (what the pilot used; weaker on Urdu).
- **Effect on results:** fewer label errors, which matters more than any model change on a small dataset.
- **Say it:** "A speech recogniser running on our own computer suggests which phrase each clip contains, and a person confirms every label against the recording sheet."
- **Report impact:** if the report says labels come from recording order, change it to "transcribed locally with Whisper and manually verified".

## D007. Novel-phrase split comes from `phrases.csv`
- **Decision:** the novel-combination test uses the rows marked `split=withheld` in `data/metadata/phrases.csv` (currently P04, P18, P30); there is no separate `novel_phrases.yaml`.
- **Why:** one source of truth for phrases; adding a phrase later needs no code change.
- **Effect on results:** none.
- **Say it:** "The phrase list itself marks which phrases are held out to test new word combinations."

## D008. Legacy files are archived, never deleted
- **Decision:** when Stage 1 and Stage 3 replace `data/metadata/manifest.csv`, `labels.csv` and `labels_auto.csv`, they move to `data/metadata/legacy/` with a README.
- **Why:** they document the 2026-11-08 pilot run.
- **Effect on results:** none.
- **Say it:** "We keep the records of the first pilot run so the history of the dataset is traceable."

## D009. Stage 1 inventory lives in `data/interim/`, one row per raw file
- **Decision:** `data/interim/inventory.parquet` plus a CSV copy (Mahnoor's paths), one row per raw file, including failed and duplicate files. Per-clip inspection records and thumbnails are cached in `data/interim/inspection/` and reused while the config hash of the `ingest` and `face_model` sections is unchanged. Duplicate files share their content-based clip_id and are inspected once.
- **Why:** the row count must always equal the file count so nothing silently disappears; caching makes re-runs take seconds.
- **Effect on results:** none on accuracy; full traceability.
- **Say it:** "Every video gets one row in a table, even broken ones, so we can always account for every file."

## D010. Capture sessions are not speakers
- **Decision:** sessions (groups by capture-time gap) are only a helper; speaker IDs are confirmed visually by Mahnoor in Stage 3.
- **Why:** Stage 1 found two different people only 34 s apart and one person with a 250 s pause; no time threshold separates speakers. Two sessions contain 2 and 3 people.
- **Effect on results:** prevents the worst possible error for a speaker-independent evaluation: the same person in train and test, or two people sharing one ID.
- **Say it:** "We did not trust recording times to tell people apart; a person checked every speaker."

## D011. Raw Laplacian sharpness is not a blur threshold
- **Decision:** Stage 1 only flags the bottom 10% for a look; Stage 6 will use a lip-contour gradient measure or a per-speaker relative score.
- **Why:** full-resolution checks showed that variance of the Laplacian mostly measures skin texture: in-focus, beardless young faces scored 15-30 while stubbled faces scored ~700. A fixed threshold would throw out children and clean-shaven speakers, not blurry clips.
- **Effect on results:** avoids a biased QC filter that would skew the speaker mix (and the beard analysis).
- **Say it:** "Our blur score turned out to react to beards, so we do not use it to reject videos without checking them by eye."

## D012. VFR is detected from packet timestamps and handled by resampling
- **Decision:** `is_vfr` = more than 1% of frame intervals differ from the median by more than 25%, or average vs nominal fps differ by more than 1%. It is informational; Stage 4 resamples every clip to 25 fps by timestamp.
- **Why:** phones drop frames occasionally (Pixel: 1-4% irregular intervals) and WhatsApp/other phones vary more (one WhatsApp clip: 60 fps nominal, 33 fps average). Assuming a constant rate would put lip movements at the wrong time.
- **Effect on results:** correct timing for every clip.
- **Say it:** "Phone videos do not record at a perfectly steady rate, so we use the real time stamp of every frame."

## D013. Long recordings are segmented by time ranges, never cut
- **Decision:** the 2 long other_phone recordings (79.6 s, 48.7 s) get a segment table (start/end times with padding) after Stage 2 (Stage 2b); no cut video files are written.
- **Why:** cutting re-encodes (quality loss) and freezes a segmentation that may need adjusting; a table can be corrected and re-run.
- **Effect on results:** these recordings become usable without quality loss.
- **Say it:** "For the long videos we store where each phrase starts and ends instead of cutting the file, so the original stays untouched."

## D014. Pilot clips live in `data/raw/pilot/` as their own source
- **Decision:** the 6 original 2026-11-08 pilot clips are kept in `data/raw/pilot/` (configured in `paths.raw_extra_dirs`), outside the Drive folder `data/raw/Ramz-videos/`. Stage 1 inventories them with `source_type = pilot`; the filename kind (pixel) is kept in `name_type`. Two of them are byte-identical to files in `Ramz-videos/`; those rows are marked `duplicate_of` the `Ramz-videos/` copy and are not inspected twice.
- **Why:** 4 of the 6 exist nowhere else (they were only recovered from the Recycle Bin on 2026-11-15). Keeping them in their own folder keeps the Drive set countable on its own and makes their origin explicit.
- **Alternatives:** copy them into `Ramz-videos/` (mixes two collections and changes the Drive count); leave them out (they would be lost again).
- **Effect on results:** 4 more labelled clips (S01/S02 x P28-P30 in the pilot labels) can be used once their speakers are confirmed in Stage 3.
- **Say it:** "The first test recordings are kept in their own folder and listed with every other video, so they cannot get lost again."

## D015. The raw dataset is add-only; a committed manifest is the source of truth
- **Decision:** `data/metadata/raw_manifest.csv` (committed) lists every raw file: path, sha256, clip_id, size, source type, provisional session, capture time. No frames, faces, audio or measurements. `ramz ingest` rewrites it from disk and prints a warning when it differs from the previous version. `ramz compare-manifest OTHER.csv` compares it with another machine's inventory or manifest by content hash (missing / extra / renamed).
- **Why:** on 2026-11-15 the Google Drive folder turned out to differ from the lab PC's folder (same total of 141, different files), and nothing in git could say which files. Media cannot be committed (privacy), but their fingerprints can.
- **Alternatives:** trust the Drive folder (it changed silently); commit the inventory (it holds face measurements and is regenerated often).
- **Effect on results:** every experiment can name the exact set of videos it used; lost or replaced files are caught by a git diff.
- **Say it:** "We keep a fingerprint list of every video in version control, so we always know exactly which recordings exist and notice if one disappears."

## D016. The blur score never excludes a clip; Stage 6 replaces it
- **Decision:** the Stage 1 mouth sharpness (variance of the Laplacian on the raw frame) stays in the inventory and in the report as information only. No stage may drop, down-weight or move a clip to another split because of it. In Stage 6 it is replaced by a per-speaker measure computed on the ALIGNED mouth crop (same size and position for every clip), e.g. each clip's lip-edge sharpness relative to that speaker's own median.
- **Why:** Stage 1 showed the raw score measures skin texture more than focus (D011): 11 of the 15 "blurriest" clips are one smooth-skinned, in-focus speaker. A fixed threshold would remove a person, not blurry clips, and bias the speaker mix and the beard analysis.
- **Alternatives:** a global threshold on the raw score (biased); no blur check at all (misses real motion blur).
- **Effect on results:** no clips lost to a false blur flag; real blur is still caught in Stage 6, where crops are comparable.
- **Say it:** "Our first blur score mostly reacted to beards, so it never removes anything; the real check compares each clip only with the same speaker's other clips."

## D017. Silero is the speech detector; the energy detector stays as a second opinion (amends D005)
- **Decision:** Stage 2 speech regions come from the Silero VAD, a small neural model shipped inside faster-whisper as ONNX and run locally on the CPU (no download, nothing leaves the machine). The energy detector from the 2026-11-08 pipeline is still computed and stored (`energy_regions`). A "speech at the very start/end, may be cut off" flag needs BOTH detectors to agree. `audio.vad: energy` switches back.
- **Why:** measured on the pilot: on the quiet long recording the energy detector found 9 speech bursts, Silero 21 that line up with the lip movement; on outdoor clips the energy detector only caught the first loud burst. Silero alone over-extends into background noise (57 "speech to the end" flags; only 4 confirmed by energy).
- **Alternatives:** energy only (misses quiet speech); webrtcvad (another dependency, weaker than Silero); a Whisper-based VAD (slow).
- **Effect on results:** better speech timing and phrase segmentation; Stage 5 still combines audio with lip movement for the final trim.
- **Say it:** "A small neural speech detector, running on our own computer, finds when people speak; a simple loudness check confirms the edges."
- **Report impact:** if the report says speech is found by an energy threshold, say "a neural voice-activity detector (Silero) with an energy check".

## D018. Whisper model by machine: large-v3 where it fits, `small` drafts marked for re-checking
- **Decision:** `whisper.use: auto` picks large-v3 when the machine has at least `model_min_ram_gb` (12 GB) of RAM and the draft model (`small`) otherwise. Every transcript and segment made with the draft carries `needs_recheck = true`; re-run with `--force` on the lab PC (31.7 GB) before labels are final.
- **Why:** Machine 2 has 7.8 GB in total and only ~1.1 GB free with a browser and VS Code open; large-v3 at int8 needs about 3 GB on its own. Measured here: `small` peaks at 0.7 GB and transcribed the 80 s recording in 36 s.
- **Alternatives:** large-v3 with paging (very slow, can freeze the laptop); medium or large-v3-turbo (~1.5 GB downloads, not yet approved).
- **Effect on results:** drafts are good enough to propose labels (28/30 high-confidence segments in recording A) but every label is still checked by a person and re-checked with large-v3.
- **Say it:** "On the small laptop we used a smaller speech recogniser for first drafts and re-checked them with the large model on the lab computer."

## D019. Long recordings: sheet-order alignment, per-segment transcripts, segment clip_ids from content + time
- **Decision:** (1) utterances from Silero regions (lip movement leads when SNR < 15 dB); Whisper word times only fill gaps. (2) Each utterance is transcribed on its own (per-segment Whisper with repetition guards), not cut out of a whole-file transcript. (3) Proposals align the utterances to the recording-sheet order (P01..P30) by dynamic programming that allows missing phrases and extra takes; the order is dropped if confident transcripts contradict it. Missing phrases are reported, never filled in. (4) A segment's clip_id = sha256 of "<parent sha256>|<padded start ms>|<padded end ms>" (first 12 hex); readable segment_id = `<parent clip_id>_s<nn>`. (5) `data/manifests/clips.parquet` lists every clip for later stages: whole files plus segments; a segmented parent is not used itself.
- **Why:** whole-file Whisper merged 7 phrases into one 20 s segment and its word times drifted, which put boundaries in the middle of phrases; per-segment transcription fixed every boundary in recording A (30/30 phrases, in order). Both long recordings follow the sheet order, which resolves Whisper's spelling errors ("کیتا بلاو" -> kitab lao). Content+time ids stay stable while the boundaries do not change and change when they do, so cached outputs never mix.
- **Alternatives:** whole-file transcript with word times (drifts); text-only matching (weak for a small model); numbering segments only (orphaned caches when boundaries move).
- **Effect on results:** 47 segments become normal clips (30 from A, 17 from B) without cutting or re-encoding the originals; labels wait for Mahnoor's approval in `data/metadata/segment_labels.csv`.
- **Say it:** "The two long videos were split by detecting each spoken phrase, and every piece was matched to the phrase list in the order it was read; a person approves each label."

## D020. Capture sessions are per recording device
- **Decision:** sessions group files of one DEVICE (`name_type`, what the filename says: pixel, other_phone, whatsapp) by capture-time gap, not of one source folder. The pilot clips (source `pilot`, filmed by the Pixel) therefore join the Pixel sessions they were recorded in (`pixel_20261106_1318` and `1324`).
- **Why:** the pilot clips were recorded in the same sittings as the Drive clips of the same people; separate `pilot_*` sessions hid that. The manifest diff shows the change (6 rows, session column only).
- **Effect on results:** none on accuracy; Stage 3 sees each sitting as one group.
- **Say it:** "Recordings made on the same phone in one sitting are grouped together, wherever the file was stored."

## D021. One official Urdu text: phrases.csv, standard form, locked; Whisper text is only a draft
- **Decision:** the Urdu text of every phrase exists in exactly one place, `data/metadata/phrases.csv`. Labels store phrase_id only; review pages, reports, the demo and (later) model targets look the text up by phrase_id (`preprocessing.urdu.official_urdu`). Code contains no Urdu literals. The text is kept in one standard form (`preprocessing.urdu.normalise`: NFC, Urdu letters instead of Arabic look-alikes such as Arabic yeh/kaf/heh, do-chashmi he kept for aspirates, single spaces, no invisible marks) and its sha256 is recorded in `data/metadata/phrases_urdu.lock.json`; a test fails whenever the text changes until Mahnoor approves and `ramz phrases --approve` updates the lock. Whisper output is stored separately (`data/interim/transcripts/`, columns `whisper_*`) and shown only as a labelled draft. `ramz phrases` also lists likely spelling errors (missing do-chashmi he for aspirated sounds, ye at the word end, HAH, a word spelled two ways).
- **Why:** in the Stage 2b review the page showed Whisper's misspelled draft (e.g. "pankar" without the aspiration) in large Urdu type where the phrase text belonged; the reviewer had to correct 25 rows by hand although phrases.csv was right all along. For a project about aspiration and retroflex contrasts, a lost do-chashmi he in a label would silently remove the very contrast being studied.
- **Alternatives:** correct Whisper's text per clip (endless, error-prone); copy the Urdu into every table (copies drift).
- **Effect on results:** labels and encodings can never differ from the approved spelling; spelling changes are deliberate and visible in git.
- **Say it:** "Every Urdu phrase is written once, checked and approved, and everything else refers to it by number; the speech recogniser's spelling is never used."

## D022. How the Stage 2b review is applied
- **Decision:** Mahnoor's download stays byte-identical in `data/metadata/segment_labels.csv`. Its meaning per segment is written out in `data/metadata/segment_label_decisions.csv` (approved / excluded / ask, start trim, reason), following her rules of 2026-11-15: "it's ..." notes = approved, the note corrects the draft spelling; "cut the first N s" = approved with the start moved N s later, measured from the start of the clip she watched (the padded start); no phrase_id = excluded with her note as the reason; unclear or contradictory rows = ask. A trimmed segment gets a new content clip_id (its range changed) and keeps `reviewed_clip_id`; takes are numbered per recording and phrase.
- **Why:** her notes are free text; the pipeline needs an explicit, checkable decision per segment, and her original file must stay as she saved it.
- **Effect on results:** 42 of 47 segments are labelled clips for training; 2 excluded; 3 wait for her answer and are not used until then.
- **Say it:** "The reviewer's notes were turned into one clear decision per clip, and her original file was kept unchanged."

## D023. Speaker IDs are assigned by Mahnoor; the pipeline only suggests one ID per session
- **Decision:** `ramz label speakers` builds a local page (one thumbnail per clip in use, grouped by device and session) pre-filled with ONE suggested ID per capture session (S01.. in capture order, WhatsApp last). Mahnoor sets the real IDs (one ID per person across files, WhatsApp, pilot clips and segments), optionally gender / beard / glasses, and saves `data/metadata/speakers.csv` (one row per clip, attributes repeated per row and checked for consistency). Byte-duplicate files inherit their original's speaker.
- **Why:** sessions are not speakers (D010: one session holds 3 people, one person spans 2 sessions, WhatsApp takes belong to a Pixel speaker); identity is a human judgement and the speaker-independent evaluation depends on it.
- **Effect on results:** correct speaker-disjoint splits; attributes allow the beard / gender analyses.
- **Say it:** "A person, not the software, decided who is who; the software only grouped the clips by recording session to make that quick."

## D024. Whole-file labels: Whisper on the speaker's own lip window, checked against other voices
- **Decision:** for each whole file, the label proposal comes from (1) a label in the filename if the name carries one (none of the current names do), else (2) local Whisper run ONLY on the stretch where this speaker's lips move (lip movement from MediaPipe, padded 0.25 s), matched against phrases.csv with a confidence (0.7 x similarity + 0.3 x margin). The whole-clip transcript is kept as a draft. Flags: low/medium confidence, a different earlier confirmed label (2026-11-08 pilot), the whole clip sounding like another phrase than the lip window, another voice speaking while the lips are still, start cut off (lips moving in the first frame or speech from the first sample). Every Whisper label is `needs_large_v3_check`.
- **Why:** the pilot showed an off-camera voice reading the phrase aloud before the speaker repeats it; whole-clip Whisper transcribed only that voice for one clip (0% of its words on the speaker's lips). Transcribing the lip window labels what the person in the video said.
- **Alternatives:** whole-clip transcript (labels the prompter); Silero regions only (they include the prompter and room voices).
- **Effect on results:** labels follow the visible speaker; clips with competing voices are reviewed by a person.
- **Say it:** "We only listened to the part of each clip where the person on screen moves their lips, so someone speaking in the background could not set the label."
- **Revised 2026-11-15 after the golden set (Mahnoor's decision): whole clip first, lip window as cross-check.** The proposal now comes from the WHOLE-CLIP transcript (in these recordings the off-camera prompt reads the same phrase the speaker then repeats, so the phrase is heard twice); the lip-window transcript is a cross-check and any disagreement is flagged for review (one-click "Use Pxx (lip window)" on the review page). "Another voice" is flagged only when the words spoken while the speaker's lips are still (the prompt) do not clearly match the proposed phrase.
- **Scores, stated truthfully:** golden set (20 whole files, labelled blind by Mahnoor): original rule (lip window first) **14/20** = a blind score; whole-clip rule **19/20** = NOT a blind score, because the rule was chosen after seeing the golden set. Why the original rule failed: Whisper `small` invents words on 1-1.6 s lip-window snippets (all 6 misses were clips where the two transcripts disagree). After Mahnoor's review, both rules are scored again against her final labels of the other 123 whole files as an independent check (reported in `reports/labels/REPORT.md`; not fully blind either, since the review page shows the whole-clip proposal).
- **Report impact:** if the report describes the automatic labelling, give both golden-set scores and say which one is blind.

## D025. Golden set, label review and the final labels.csv
- **Decision:** 20 whole files (seeded, spread round-robin over sessions, excluding clips with an earlier confirmed label) are labelled BLIND by Mahnoor on `golden.html` (no proposal, no file name) and do not appear on the review page; the agreement with the automatic proposals is reported. All other whole files go through `review.html` (approve / wrong phrase / exclude with reason, flagged first). `data/metadata/labels.csv` (one row per clip in use: clip_id, parent_clip_id, speaker_id, phrase_id, take, label_source = filename / whisper / segment_review / manual, confidence, approved_by, excluded, exclude_reason, needs_large_v3_check) is written by `ramz label finalize` from speakers.csv, the segment review, label_review.csv and golden_labels.csv. Unreviewed clips have an empty approved_by and are not used for training.
- **Why:** an honest error rate of the automatic labels needs labels made without seeing them; every training label must be approved by a person (hard rule 2).
- **Effect on results:** known label accuracy; no unapproved label reaches training.
- **Say it:** "Twenty clips were labelled blind to measure how often the automatic labels were right, and a person approved every label used for training."

## D026. Proposals are matched only against the session's phrase set; ties and later rule changes handled honestly
- **Decision:** `labels.phrase_sets` names sets of phrases (rows of phrases.csv where a column has a value: `sheet30` = the 30-phrase recording sheet P01-P30, `all_recorded`); `labels.session_phrase_sets` says which set each session was recorded from (first matching session pattern wins; today `"*": sheet30`). Whole-file proposals are matched only against that set. Ties (several phrases equally similar) are flagged, broken by the speaker's lip-window transcript when it points to one of them, else by sheet order (never by sort internals). A label Mahnoor approved is never changed by a later re-draft: `ramz label finalize` keeps the approved phrase and prints it. The scores of the rules as they were when the golden set was labelled and when Mahnoor reviewed are frozen in `data/metadata/label_proposals_frozen.csv` (rebuilt from the cached transcripts with the code of that time; it reproduces the recorded 14/20, 19/20, 88/123 and 112/123 and every approve / correct decision exactly).
- **Why:** all current recordings used the 30-phrase sheet, and 4 wrong proposals had gone to P31-P35, which nobody recorded as single clips. Restricting the set exposed 12 ties whose winner depended on the order of an internal sort (2 of them changed their proposal); the guard caught them and kept her approved labels.
- **Effect on results:** the current rules score 134/143 (whole-clip) and 104/143 (original) on the final labels, but these are IN-SAMPLE (the refinements were made after seeing the labels): they are never quoted as test scores. The test scores remain 14/20 (blind) and 19/20 / 112/123 (not blind). On the frozen golden set the refined rules would score 18/20 and 13/20.
- **Say it:** "Each recording is only compared with the phrases its speaker was asked to read; the accuracy we quote is the one measured before we tuned anything."

## D027. Encodings and the CTC length check
- **Decision:** `ramz label encode` writes `data/metadata/encodings/` (committed): classifier class ids for `encodings.class_set` (P01-P30 -> 0-29), character / word / phoneme vocabularies (ids 0 = <blank>, 1 = <pad>, 2 = word separator for characters and phonemes), the id sequences per phrase and a content hash. Characters and words come only from the approved phrases.csv; phonemes from `data/metadata/lexicon.csv` (Urdu word copied from phrases.csv, phonemes drafted in an ASCII notation with a note on every uncertain sound, status `draft` until Mahnoor approves and `--approve-phonemes` locks it). Ids are never renumbered: new tokens are appended. The CTC check counts, for every labelled clip, the 25 fps frames inside the speaker's OWN lip-movement window (padded 0.25 s; never the off-camera prompt) against the label length plus a blank between equal neighbours, at the configured stride and at strides 1, 2, 4.
- **Why:** a previous Urdu LipNet paper could not compute its CTC loss; checking the lengths on the real trimmed clips before training avoids that. Stable ids keep trained models valid when phrases are added.
- **Effect on results:** at stride 1 and 2 every clip fits every label type (tightest: 2.4x the frames needed for characters, 2.1x for phonemes); at stride 4, 94 clips are too short for characters and 112 for phonemes (words always fit). A CTC model must therefore keep at least half the 25 fps frame rate in time.
- **Say it:** "Before training we checked that every clip has enough video frames for its letters and sounds, using only the part where the speaker's lips move."
- **Report impact:** any CTC model in the report must keep a temporal stride of at most 2 at 25 fps (or the clips must be resampled to a higher frame rate).
- **Phoneme approval (2026-11-15):** Mahnoor approved the phonemes of P01-P30 as drafted (36 words, locked by hash in `data/metadata/lexicon.lock.json`). The 17 words that occur only in P31-P40 stay PROVISIONAL (not locked) because nobody has recorded those phrases yet; barah karam may be pronounced with the izafat vowel (barah-e karam). They are approved after recording and listening. Phrase status in the encodings report: approved (all words approved) or provisional.

## D028. Stage 4 landmarks: two-pass MediaPipe only, no fallback detector; flags relative to each speaker
- **Decision:** landmarks come from MediaPipe Face Landmarker alone, in two passes (face search on a downscaled copy of the frame every 5 frames, then 478 points on a 1.8x face crop cut from the FULL-resolution frame, tracked from frame to frame). Isolated one-frame jumps are rejected and gaps up to 5 frames interpolated; every frame records which pass produced it. No fallback detector was added: RetinaFace / FAN need PyTorch, which Mahnoor asked not to install, and the full run did not need one (MediaPipe found the face in 11,574 / 11,574 frames of all 188 clips, all from the full-resolution crop; no interpolation, no rejected jump, no second face). If a later recording loses the face, the planned fallback is a lightweight detector without PyTorch (OpenCV YuNet or MediaPipe's own face detector), downloaded only after asking.
- **Flags (never failures, for Stage 6):** absolute yaw over 30 deg, absolute pitch over 20 deg, mouth narrower than 40 px, missing / interpolated / downscaled-only frames, a second face, little lip motion (lip-opening range below 0.05), and head pitch or eye gaze DOWN compared with the speaker's own median (pitch p90 more than 8 deg above it; eyeLookDown median more than 0.12 above it). Pitch and eye gaze are measured relative to the camera, so a phone held below eye level makes a whole session look "up" in pitch and "down" in gaze (pitch medians -13 to +9 deg by session); comparing each clip with its own speaker removes that. Thresholds were set from the distributions of this data (above the 99th percentile for pitch, top ~2.5% for gaze) and checked on the overlays; they live in `landmarks_report.flags` (not in the landmarks cache hash, so changing them never re-runs the landmarks).
- **Pitch sign:** positive pitch = head tipped down (checked on S02 segments against the nose dropping below the eye line, r = 0.87 / 0.92; unit test on a rotation matrix).
- **Why:** MediaPipe on a full-resolution face crop handles the small (WhatsApp) and bearded faces of this data; a second detector would add a large dependency for zero recovered frames.
- **Alternatives:** RetinaFace / face-alignment (PyTorch), YuNet / BlazeFace (light, not needed yet); absolute pitch / gaze thresholds (they flag camera height, not behaviour).
- **Effect on results:** every clip has a landmark in every frame; 8 of 188 clips carry a flag (5 eyes-down and 3 head-down clips, all from S01, S02 and S05 reading or glancing at the sheet; 1 clip whose lips barely move, S07 P12). Mouth width of a single frame also shrinks when the lips round, so Stage 6 should use the median mouth width (or inter-ocular distance) as the resolution measure, not the per-frame minimum.
- **Say it:** "The face tracker found the speaker's face in every frame of every clip, so no second detector was needed; clips where the speaker glanced at the phrase sheet are marked for the quality check, not removed."
- **Report impact:** if the report names a fallback face detector (RetinaFace / FAN), say it was not needed on the recorded data (100% detection) and that a light detector without PyTorch is the plan if new recordings need one.

## D029. Licences of auto-AVSR (code, pretrained visual weights, training data), checked before Stage 5
Checked 2026-11-15 from the official pages (auto_avsr README and LICENSE, VGG LRS2 / VoxCeleb pages, AVSpeech download page, arXiv LRS3 paper, TED usage policy, mpc001 Visual_Speech_Recognition_for_Multiple_Languages). Not legal advice.
- **Code (github.com/mpc001/auto_avsr):** Apache License 2.0, "Copyright 2023 Imperial College London (Pingchuan Ma)". Free to use, modify and show in a report or demo, also commercially, with the licence notice and attribution. The README adds: "The pre-trained models provided in this repository may have their own licenses or terms and conditions derived from the dataset used for training."
- **Pretrained VSR weights** (all on Google Drive, 250 M parameters each, so about 1 GB per file; no separate licence given): `vsr_trlrs3_base.pth` (LRS3, 438 h, WER 36.0), `vsr_trlrs3vox2_base.pth` (LRS3 + VoxCeleb2, 1759 h, WER 24.6), `vsr_trlrs2lrs3vox2avsp_base.pth` (LRS2 + LRS3 + VoxCeleb2 + AVSpeech, 3291 h, WER 20.3). The datasets are inferred from the file names; the README does not name them. They inherit the terms of their training data:
  - **LRS3-TED:** the official page (`lrs3.html`) returns 404 and no dataset licence was found; the paper calls it a benchmark "available for general research". The source videos are TED / TEDx talks, which TED shares under CC BY-NC-ND 4.0 (non-commercial; commercial use needs a TED licence).
  - **LRS2-BBC:** "available for non-commercial, academic research" after signing a Data Sharing agreement with BBC R&D. The related mpc001 repo adds that BBC content must not train models that are sold commercially and may be used only for comparative or benchmarking purposes.
  - **VoxCeleb2:** metadata CC BY-SA 4.0; the videos are YouTube videos with no stated licence; downloads are withdrawn from the official page.
  - **AVSpeech:** CC BY 4.0 (Google LLC) for the annotation CSVs; the videos are YouTube videos with no stated licence.
- **What this allows us:** research and the FYP report: yes for all three checkpoints (non-commercial academic use, with citation of Ma et al., ICASSP 2023 and the datasets). A public demo: only as a NON-commercial academic demo, with attribution, never redistributing the weights; prefer `vsr_trlrs3vox2_base.pth` there (it avoids the BBC-agreement data of LRS2). Any commercial use would need permissions from TED / BBC / the authors: out of scope for the FYP.
- **Not yet done:** the weights are not downloaded (lab PC, about 1 GB each; ask first, hard rule 11).
- **Say it:** "The pretrained code is open source; the pretrained weights come from research datasets that allow non-commercial academic use, which is what our project is."
- **Report impact:** cite auto-AVSR (Ma, Haliassos, Fernandez-Lopez, Chen, Petridis, Pantic, "Auto-AVSR: Audio-Visual Speech Recognition with Automatic Labels", ICASSP 2023, doi 10.1109/ICASSP49357.2023.10096889), name the checkpoint and its training data, and state that the demo is non-commercial.
- **Mean-face file `20words_mean_face.npy` (downloaded 2026-11-16, 1,168 bytes, sha256 dbf68b20...1422):**
  - **What it is:** 68 x 2 averaged landmark coordinates, 136 numbers. It contains no image and no person.
  - **Licence:** it ships inside the auto-AVSR repository, so it falls under that repository's Apache 2.0 licence.
  - **Origin (inferred from the name only, not stated by the authors):** an average over a 20-word subset of a lip-reading dataset, probably LRW, which comes from BBC footage.
  - **Allowed:** use in research, the report and a demo with attribution; redistribution with the licence notice.
  - **What we do:** keep it in the git-ignored `.cache/` and record its sha256 and URL in the config (not committed, so the repo stays code-only).
- **Summary, what is allowed** (non-commercial = no selling, no paid service):

  | Item | Research | FYP report / thesis | Public demo |
  |---|---|---|---|
  | auto-AVSR code (Apache 2.0) | yes | yes, cite the paper | yes, keep the licence notice |
  | mean-face file (Apache 2.0, part of the repo) | yes | yes | yes |
  | weights `vsr_trlrs3vox2_base.pth` (LRS3 + VoxCeleb2) | yes | yes, name the checkpoint and its data | yes, if non-commercial with attribution; never redistribute the weights |
  | weights `vsr_trlrs2lrs3vox2avsp_base.pth` (adds BBC LRS2 + AVSpeech) | yes, for comparison | yes, as a comparison | no: the BBC terms limit LRS2 content to non-commercial academic research, benchmarking only |
  | datasets themselves (LRS3, LRS2, VoxCeleb2, AVSpeech) | not needed (we use only the weights) | cite them | not redistributed |

- **Not legal advice.** For a publicly hosted demo, a short confirmation from the supervisor or university is sensible.
- **Model choice (Mahnoor, 2026-11-16):**
  - **Main model:** `vsr_trlrs3vox2_base.pth` (LRS3 + VoxCeleb2).
  - **Comparison only:** `vsr_trlrs2lrs3vox2avsp_base.pth` (adds BBC LRS2 + AVSpeech), never in the demo.
  - **Commercial use** of Ramz would need other weights: ones trained on data that allows commercial use, or our own, trained only on our recordings.

## D030. Stage 5 alignment: our template, and an exact replica of the auto-AVSR mouth crop
- **Decision (our views `mouth`, `face`, `landmarks`):**
  - **Transform:** per frame, a least-squares similarity transform maps 6 rigid MediaPipe points (the 4 eye corners, nose root 6, nose tip 1) onto a fixed template. The template's origin is between the outer eye corners, and its unit is their distance (IOD).
  - **Template:** the medians of all 11,574 frames of the 2026-11 data, made left/right symmetric and frozen in `alignment.template`, so new data never moves existing crops.
  - **Crops:** the mouth crop is a fixed window of 1.2 IOD, centred 0.78 IOD below the eyes. It covers the lip extent (p99 0.34 x 0.31 IOD), the spread of the mouth centre (0.64-0.83) and the chin (p99 at 1.38). The face crop is 2.2 IOD.
  - **Motion kept:** the transform uses only rigid points, so lip and jaw movement stay in the crop.
- **Decision (`mouth_pretrained`):** auto-AVSR's own steps, re-implemented from its code (D029; `align.avsr_*`):
  1. Landmarks are interpolated, then averaged over +/-6 frames and re-centred on the current frame.
  2. `cv2.estimateAffinePartial2D(..., LMEDS)` maps the 8 stable points (68-point ids 28, 33, 36, 39, 42, 45, 48, 54) onto `20words_mean_face.npy`, a 256 x 256 frame. Its sha256 is recorded in the config.
  3. A 96 x 96 patch is cut around the mean of mouth points 48-67, with their rounding, and stored RGB.
  4. At load: /255, centre crop 88, grayscale, normalise 0.421 / 0.165.

  **Mapping our points to their layout:** semantic points map one to one: eye corners 33/133/362/263, mouth corners 61/291, the lip contours, nose tip 1, nose base 2, and the bridge interpolated from 6 to 1. Contour samples (jaw, brows, eyelids, nostrils) use the nearest vertex of the same contour after alignment. After alignment our stable points lie 0.4-4.4 px from the reference in its 256 px frame, and the mouth centre 2 px.

  **Two config switches** let the lab PC compare against their exact pipeline:
  - `views.mouth_pretrained.align`: `fan68` (default) or `blazeface4` (their MediaPipe path: BlazeFace 4 key points, built into mediapipe, no download).
  - `views.mouth_pretrained.antialias`: `true` (default) or `false` (their exact steps: warp the frame into 256 x 256, then slice the patch; a test shows the result is byte-identical to theirs).

  Which combination works better is measured when fine-tuning on the lab PC (validation speakers). Changing a switch re-runs only `ramz views`.
- **Two deliberate differences:**
  - Frames are shrunk with area averaging before the warp. Our faces are 3-5x larger than LRS3's, so a direct bilinear warp would alias.
  - Crops are stored losslessly; theirs were re-encoded as mp4. Stage 8's compression augmentation covers that gap.
- **Why:** pretrained weights only work when the input looks like their training input, and our own views need the same mouth size and position at any resolution or distance.
- **Effect on results:** the same mouth framing in every clip, for every speaker and device, and a pretrained-compatible view without running their RetinaFace / FAN detector, which needs PyTorch.
- **Say it:** "Every mouth crop is cut the same way regardless of phone or distance, and the crop for the pretrained model reproduces that model's own preprocessing step by step."
- **Report impact:** describe the mouth crop as template-aligned (a similarity transform on eye and nose points), not as a fixed box around detected lips, and name auto-AVSR's preprocessing as the source of the pretrained-model crop.

## D031. Smoothing of the crop transform: Savitzky-Golay, window 11
- **Decision:** smooth the per-frame transform parameters (log scale, angle, translation) with a Savitzky-Golay filter, window 11, order 2.
- **Measured (47 clips, mouth-view pixels):**

  | Filter | Noise (median second difference of the crop centre) | Lag behind head motion |
  |---|---|---|
  | none (raw) | 1.33 | none |
  | Savitzky-Golay, window 7 | 0.40 | 0 frames (centred) |
  | Savitzky-Golay, window 11 | 0.23 | 0 frames (centred) |
  | One-Euro | 0.24 | 1 frame typically, up to 3 (causal) |

  What the filter removes, checked by its lag-1 autocorrelation: window 11 removes only uncorrelated noise (0.02). Window 15 starts to remove correlated, real motion (0.20), and window 7 leaves noise in (-0.36).
- **Why:** window 11 gives the same noise reduction as One-Euro with no lag. Processing is offline, even in the demo, which receives a whole video, so a centred filter is allowed. One-Euro would be the choice for live video.
- **Alternatives:** One-Euro (lags); Savitzky-Golay 7, the CLAUDE.md default (leaves noise); no smoothing (crops shake about 1.3 px per frame).
- **Say it:** "We measured how much the crop shakes with each filter and chose the one that removes the shake without lagging behind the head."

## D032. The training trim is the speaker's own lip-movement window; occlusion guard
- **Decision:**
  - **Lip episodes:** found from THIS speaker's inner-lip opening, using the Stage 2b rule `segments.lip_episodes`, now on the precise Stage 4 landmarks at 25 fps.
  - **Grouping:** episodes closer than 0.6 s form one utterance.
  - **Choosing the utterance** (the `trim_source` value):

    | Case | Kept | `trim_source` |
    |---|---|---|
    | Speech overlaps lip movement | the utterance overlapping the speech most | `both` |
    | Speech covers more than 80% of the clip, or overlaps no lip movement | the utterance with the most lip movement | `visual` |
    | No lip movement at all | the whole clip, flagged | `full_fallback` |

    The 80% case is common: Silero often merges the prompt and the repeat into one speech region, and the 11-10 room has background voices.
  - **Padding:** 0.25 s on each side.
  - **Audio never sets the window on its own,** so the off-camera prompter, who speaks while these lips are still, is never inside it.
  - **Views keep the full clip;** the trim is metadata.
- **Occlusion guard:** MediaPipe gives no per-point confidence, so a frame is flagged when the lip contour jumps: robust z > 6 AND more than 0.12 IOD per point in one frame. The absolute floor is needed because fast speech reaches 0.07 (S04 opening wide), which a z-score alone flagged as occlusion in the pilot.
- **Per-clip lip motion:** p90 - p10 of the inner lip opening inside the trim, stored for every clip. Mahnoor asked to track whether low-movement speakers do worse (Stage 6).
- **Say it:** "Each clip is trimmed to the stretch where the person on screen moves their lips, so the voice that read the phrase to them first is never part of the training input."
- **Checked on all 188 clips (2026-11-16):**
  - **Trim sources:** 140 clips trimmed on lips + speech (`both`), 48 on lips alone (`visual`), 0 fallbacks. The trims keep 62% of the frames; median length 1.50 s (0.96-2.44 s).
  - **CTC:** with the new trims, no clip is too short at stride 1 or 2.
  - **Stage 2's 33 "beginning may be cut off" files:** none has the speaker's lips open or moving at the clip start. The speech at second 0 was the prompter, not a cut-off speaker. The same holds for the 3 "end may be cut off" files.
  - **32 clips with a boundary note, looked at one by one:** no trim cuts a phrase.
    - **Whole files:** resting parted lips (S10), a recording starting at the lip onset (S07 P05), and speech ending 0.08 s before the recording (S12 P12). In S13 P21 the phrase is said twice, the first take cut by the recording start, and the trim keeps the complete second take.
    - **S01's long recording:** she keeps her mouth open between phrases. In 3 segments (P15, P17, P23), up to 1-2 frames of lip onset may lie before the approved Stage 2b segment start, which was set from her voice onset minus 0.25 s.

## D033. Pre-roll: an approved segment's view may start a few frames early, at the speaker's own lip onset
- **Decision (Mahnoor, 2026-11-16; open question 13):**
  - **Which segments:** only those listed in `data/metadata/view_preroll.csv` (committed: today S01 P15, P17, P23).
  - **What changes:** the views may start up to `trim.preroll_max_frames` = 5 frames before the approved segment start, when the speaker's own lip onset begins earlier. The segment is a time range in the original video, so those frames exist.
  - **How many frames:** walk back from the segment's first frame while the lip opening keeps falling, i.e. to the closure the phrase starts from.
  - **Unchanged:** the segment's clip_id, label and approved range.
  - **Recorded per clip:** `preroll_frames` and `view_start_s` in the views sidecar and `manifest_views`, and the measured frames in the CSV.
- **Measured:** P15 1 frame, P17 2 frames, P23 1 frame. Decoding from the earlier start gives byte-identical frames for the overlapping part, checked for k = 1, 3, 5.
- **Note:** `trim.preroll_max_frames` sits in the hashed `trim` section, so adding it re-ran all 188 views once (2026-11-16). The other 185 trims are identical to the committed Stage 5 report, row by row.
- **Say it:** "For three phrases where the speaker's lips started moving a frame or two before the segment we cut, the mouth crop starts a little earlier; the labels did not change."

## D034. Stage 6 QC: per-clip metrics inside the trim, normalised per speaker and per phrase (APPROVED 2026-11-16)
- **Proposed:** `ramz qc` measures every clip inside its trim on the aligned crops.
  - **Normalised per speaker:** blur (sharpness of the aligned mouth crop, relative to the speaker's median, because texture differs by face: D011, D016) and head pose (relative to the speaker's median, because camera height shifts whole sessions).
  - **Normalised per phrase:** lip motion, computed as the mean of vertical opening and width change, each relative to the median of the same phrase across speakers. Rounded vowels narrow the lips instead of opening them, and a measure over the whole clip hides short openings (S07 P12: 0.048 over the whole clip, normal inside the trim).
- **Proposed thresholds:** in `qc.thresholds`, with reasons in `docs/STAGE6_QC_PROPOSAL.md`.
  - **Result:** 178 pass, 10 warn, 0 fail.
  - **The 10 warns:** 8 low lip motion (S07 x3, S05 x2, S06, S02, S09 P29) and 2 blur (S08 P28, S13 P21 WhatsApp).
  - **Never a fail:** low lip motion is a warn only, because it is a real property of the speaker or take and part of the research question.
  - **Guards for new data and the demo:** the other thresholds (mouth size, pose, occlusion, light, trim length) flag nothing in today's data.
- **Status:** `qc.approved: false`, so no status is written. After approval, `ramz qc` writes `data/manifests/qc.parquet`: status, quality_score (1 - 0.25 per warn, minimum 0.25; fail = 0) and reasons. A fail only keeps a clip out of training (Stage 7); nothing is deleted.
- **Say it:** "We measured image quality and lip movement for every clip against the same speaker and the same phrase, and flagged clips for attention instead of throwing any away."
- **Approved by Mahnoor (2026-11-16) as proposed.**
  - **Statuses written:** 178 pass, 10 warn, 0 fail (`data/manifests/qc.parquet`).
  - **Warns stay in training:** low lip motion is warn-only and never a fail; blur warns stay in training too.
  - **Recorded in the QC report:** S02's long recording refocuses at 34.9 s (sharpness about 1.6x afterwards, same brightness).

## D035. Cache keys: settings that affect only specific clips are checked per clip
- **Decision:** a setting that changes the output of specific clips only is left out of the stage's global config hash (`views.PER_CLIP_SETTINGS`; today `trim.preroll_max_frames`, used only by the approved pre-roll list). Each clip stores the values that apply to it (`clip_settings` in its sidecar), and a clip re-runs only when those values change.
- **Why:** adding `preroll_max_frames` to the hashed `trim` section had re-run all 188 views for a change that affects 3 clips.
- **Check:**
  - Moving the setting out of the key re-ran all 188 views once. The manifest is identical before and after, apart from runtime.
  - Changing `preroll_max_frames` now re-runs only the 3 approved clips (dry run: 185 skipped).
  - A test guards it.
- **Say it:** "Changing a setting re-processes only the clips it affects."

## D036. Speaker folds: a balanced seeded search over data facts; StratifiedGroupKFold as the reported baseline
- **Decision (Mahnoor, 2026-11-16):** the 5 speaker folds come from a seeded local search (200 restarts, moving and swapping speakers) that minimises one stated objective built from DATA FACTS ONLY:
  - clip-count balance,
  - at most one woman per fold,
  - QC-warn spread,
  - test-phrase coverage,
  - the training-clip shortfall below `splits.min_train_reps`,
  - a heavy penalty for a phrase with no training clip.

  Model results never enter the fold choice (a test checks what the objective can see). scikit-learn's StratifiedGroupKFold (groups = speakers, strata = phrases, best of 1,000 seeded random states) is computed and reported as the baseline.
- **Why:** with 13 speakers of very different sizes (S01 has 30 of 188 clips), the greedy StratifiedGroupKFold leaves one fold with 57 clips (others 32-33). The search gives 44 / 33 / 43 / 35 / 33, at most one woman per fold, 1-3 QC warns per fold, and every phrase with at least one training clip (cost 0.72 vs 0.91).
- **Effect on results:** test folds of similar size and composition, so fold-to-fold variance reflects speakers, not split accidents.
- **Say it:** "We split by speaker and balanced the folds on clip counts, phrases and gender using only facts about the data, never on how a model scored."
- **Report impact:** describe the folds as speaker-grouped and balanced by a seeded search, and report StratifiedGroupKFold as the comparison.

## D037. Sticky folds, validation speakers, WhatsApp and the reporting rule
- **Sticky folds (Mahnoor):**
  - When new recordings are added, speakers in the latest frozen version keep their fold and their validation role.
  - New speakers are placed where the same objective stays lowest.
  - A full re-balance (`ramz splits --rebalance`) is a deliberate, recorded decision at a major dataset version.
  - Frozen versions `data/metadata/splits/<scheme>_v<n>.csv` (+ .json with seed, method, cost, folds, the StratifiedGroupKFold baseline and approval) are never overwritten; a change makes a new version.
  - Every row records the dataset hash: clips, speakers, phrases, takes, sources, QC statuses, the approved Urdu text and the withheld set.
- **Validation speaker:** in every fold one TRAINING speaker is held out for early stopping and tuning, and the test fold is never used for tuning. The rule: at least 10 scored clips; then the fewest phrases left below 3 training clips; then not already a validation speaker; then most phrases; then about 15 clips; then speaker id.
- **WhatsApp:** S13's 6 WhatsApp clips train when S13 trains and are never scored in validation or test. Tested: when S13 is the test or validation speaker, none of his clips (WhatsApp included) is in that fold's training set.
- **Reporting rule:** LOSO folds of S04 (1 clip) and S10 (3 clips) are tiny, so results are always reported as mean +/- std over folds plus the clip-weighted (pooled) accuracy, with a per-speaker table.
- **Confound:** all women were recorded on the other phone and all men on the Pixel, so gender and device cannot be separated in this data (noted in the split report and the recording guide).

## D038. Novel-phrase set: P02, P04, P30 (P18 moved back to normal training)
- **Decision (Mahnoor, 2026-11-16):** the withheld phrases (`split=withheld` in phrases.csv) are P02 *darwaza band karo*, P04 *khirki band karo* and P30 *mujhe dekho*. P18 *wahan baitho* returns to normal training and testing, because P17 / P18 (*yahan* / *wahan baitho*) is a minimal pair the research question needs.
- **Checks:**
  - none of the three is in a minimal-pair group (the groups are still drafts);
  - every word of the three occurs in the training phrases of every fold;
  - only the `split` cells of P02 and P18 changed in phrases.csv, so the Urdu lock is unaffected.
- **Effect:** the novel-phrase scheme (word / character / phoneme models only) has 20 withheld test clips over the 5 folds, scored separately.
- **Report impact:** the novel-phrase set in the report becomes P02, P04, P30 (it was P04, P18, P30).

## D039. Export package for training the phrase classifiers (`ramz export`)
- **Decision (Mahnoor, 2026-11-18):** `ramz export` builds `data/exports/ramz_export_v1_<short commit>.zip` (git-ignored). Everything is trimmed to the speaker's own lip window and is per clip in use.
  - **ROI:** `roi/<clip_id>.npy`, uint8 (T, 96, 96). The Stage 5 `mouth_pretrained` crop (auto-AVSR alignment), converted to gray with torchvision's weights (0.2989, 0.587, 0.114), BEFORE the model-time centre crop 88 and normalisation (mean 0.421, std 0.165).
  - **Lip features:** `landmarks/<clip_id>.npy`, float32 (T, 170): 40 lip points in template coordinates, mouth width, outer / inner height, inner / outer opening ratio, and first differences. Per-frame geometric normalisation only, no dataset-level standardisation. Validity masks are written only for clips with interpolated frames (none today).
  - **Metadata:** `index.csv` (labels, official Urdu, device, QC, `scored`, `fold0..fold4` roles), `classes.json`, phrases.csv + its Urdu lock, the frozen v1 split files, `splits/loso_assignments.csv`, README.md, `export_meta.json` and SHA256SUMS.txt.
  - **Never included:** the face view, raw video, audio or full faces. Speaker IDs are metadata only.
- **Checks:** the package is loaded back after building (`check_export`):
  - shapes, dtypes and labels;
  - no speaker in two roles of any fold;
  - WhatsApp never scored;
  - no forbidden files.

  A test also shows that the README's model-time recipe on the exported gray ROI equals auto-AVSR's own transform of the stored RGB crop, up to the uint8 rounding of the gray value (at most 0.5/255).
- **Privacy:** the ROI shows the mouth area of consenting speakers. The README asks that the package stays inside the project team and is never uploaded to online services or public repositories.
- **Say it:** "Our teammates got only mouth crops and lip measurements, with the fold assignments fixed, so every model is trained and tested the same way."

## D040. Lossless mp4 copies of the trimmed clips for the private Drive (`ramz export --mp4`)
- **Decision (Mahnoor, 2026-11-18):** `ramz export --mp4` writes `ramz_export_v1_<commit>_mp4.zip` with every trimmed clip as LOSSLESS H.264 mp4 at 25 fps, named `<clip_id>_<speaker_id>_<phrase_id>.mp4`.
  - **`mouth_pretrained/`:** gray 96x96, `libx264 -qp 0`, monochrome 4:0:0, tagged full range (metadata only). Identical to `roi/*.npy`.
  - **`mouth/`:** 112x112 RGB via `libx264rgb -qp 0`. RGB is coded directly, because an RGB -> YUV conversion would round the pixels.
  - **Also in the zip:** index.csv, splits/, phrases.csv + lock, classes, README with a PyAV loader.
  - **Never included:** the face view.
- **Verification:**
  - Every file is decoded back with ffmpeg and with PyAV and compared byte for byte with the stored array BEFORE the zip is written; any mismatch stops the export.
  - Tests cover random-noise frames (the worst case for a codec) and show that the gray mp4 equals `roi/<clip_id>.npy`.
- **VLC 3.0.18:** plays both kinds. It reads every sample and decodes with its H.264 decoder (software for 4:0:0, since the GPU decoders do not support that profile).
  - Its RGB on-screen-display overlay fails ("blending RGBA to GBR8"), which is cosmetic.
  - Its snapshot filter rescales frames (96 -> 98 rows), so player screenshots are not a pixel-exact check. The README says so.
- **Say it:** "The mp4 copies are lossless: decoding them gives back exactly the same pixels as the arrays we trained on."

## D041. One-time, limited exception to hard rule 4: mouth-only clips in the ChatGPT, Claude and Gemini chat apps
- **Decision (approved by Mahnoor, 2026-11-21):** for the supervisor's requested baseline ("can general AI models lip-read Urdu?"), 30 MOUTH-ONLY clips may be sent, by hand, to the ChatGPT, Claude and Gemini chat apps. This is a one-time, limited exception to hard rule 4. **Everything else in rule 4 stays the same.**
  - **What may leave this machine:** only the materials of `Models_Comparison/prepare_manual.py`. That is the Stage 5 `mouth` view (112 px, upscaled bicubic to 384 px) of 30 clips, trimmed to the speaker's own lip window, as an 8-frame image (`frames.png`) or a silent 25 fps video (`video.mp4`, checked with ffprobe to have no audio stream). Plus the text prompts (phrase list only).
  - **Never sent:** audio, face crops, full frames, raw videos, names, speaker or clip IDs. Files are named by neutral codes `C01..C30` and carry no metadata that reveals the clip.
  - **Where:** only the ChatGPT, Claude and Gemini chat apps, in temporary / incognito chats with model training turned off where the app allows it. No API and no other service. Mahnoor uploads the files herself.
  - **The clips:** one per phrase P01-P30, QC `pass`, Pixel / other_phone / Pixel pilot (no WhatsApp), labels from `data/metadata/labels.csv`, speakers spread as evenly as possible (Hungarian assignment with convex slot costs, ties by seed 1337: S04 1 clip, the others 2-3).
- **Why:** the supervisor asked for this baseline. The API route (`compare_models.py`, Rabail's 11-video report) needs paid credits that we do not have. The chat apps are free. Consent covers every speaker (2026-11-15), and a mouth crop shows far less of a person than the full-frame videos that the API route would send.
- **Design:**
  - **K30:** pick 1 of the 30 phrases. One fixed shuffled letter list A..AD; the reply example is `<letter>, <confidence>`, so no real letter is suggested.
  - **K2:** true phrase vs its look-alike partner. Only for the clips whose phrase is in P19/P20, P17/P18, P13/P24, P07/P08 or P14/P18 (9 clips; P18 is asked against P17).
  - **No-image control:** the K30 list with no image, 5 times per app. It shows each app's favourite guesses.
  - **Optional `gemini_frames`:** Gemini with `frames.png` instead of the video, because Gemini may sample a video at only about 1 frame per second.
  - **Scoring:** `score_manual.py` reports accuracy with a 95% Wilson interval, chance, a one-sided binomial p-value, valid reply rate, macro F1, and confidence when right vs wrong.
- **Kept local (git-ignored `Models_Comparison/manual/`):** every image, video, the answer key and the answers. Only the two scripts, the test and this note are committed.
- **Alternatives:** the API script (paid; full frames); a locally run open vision model (no upload, but not what the supervisor asked for, and it needs a GPU); no baseline.
- **Effect on results:** none on Ramz. This is an outside baseline. The chat apps are not deterministic and change over time, so the app's model name and the date are recorded with every answer.
- **Report impact:** the baseline chapter should say that the chat apps saw mouth-only crops (not full faces), and say which input each app got: 8 frames for ChatGPT / Claude, video for Gemini, and frames for `gemini_frames`.
- **Say it:** "With the speakers' consent and only for this one test, we showed 30 silent mouth-only clips to the free ChatGPT, Claude and Gemini apps. No faces, no sound, no names."

