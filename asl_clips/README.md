# asl_clips/ — add your own sign videos here

The original clips were **removed from this repository**. Most of them came from the
[ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) dataset, whose
license does not allow redistributing its videos; the rest were recordings of our team.

The app works without them: sign recognition (Sign → Text/Audio) does not use these clips.
They are only used by **Text/Audio → Sign** (a word with no clip is skipped; the server
log says `Skipped (no clip)`) and **Learn mode** (which only lists words that have a clip,
so it stays empty until you add some).

## How to add clips

1. Record or find one short video per sign (a few seconds, the signer centred).
2. Save it here as **MP4 (H.264)** so every browser can play it, named exactly as in the
   tables below: lowercase, spaces replaced by `_` (e.g. `thank_you.mp4`).
3. Restart the server (`./run.sh`). On start it prints how many clips it found.

Which English words map to which file is set in `asl_dictionary.py` (and word variants in
`text_processing.py`); add an entry there to support a new word.
Optional: letter clips `a.mp4` … `z.mp4` let the app fingerspell words it has no clip for.

## The 99 recognised words (99 files; "food" reuses `eat.mp4`)

| File | File | File | File |
|---|---|---|---|
| `afternoon.mp4` | `angry.mp4` | `apple.mp4` | `baby.mp4` |
| `bad.mp4` | `banana.mp4` | `beautiful.mp4` | `big.mp4` |
| `book.mp4` | `boy.mp4` | `bread.mp4` | `brother.mp4` |
| `car.mp4` | `cheese.mp4` | `children.mp4` | `class.mp4` |
| `clean.mp4` | `coffee.mp4` | `cold.mp4` | `come.mp4` |
| `day.mp4` | `dirty.mp4` | `drink.mp4` | `eat.mp4` |
| `excuse_me.mp4` | `family.mp4` | `father.mp4` | `fine.mp4` |
| `friend.mp4` | `girl.mp4` | `go.mp4` | `good.mp4` |
| `goodbye.mp4` | `happy.mp4` | `have.mp4` | `hear.mp4` |
| `hello.mp4` | `help.mp4` | `home.mp4` | `hot.mp4` |
| `how.mp4` | `hungry.mp4` | `know.mp4` | `learn.mp4` |
| `like.mp4` | `look.mp4` | `man.mp4` | `milk.mp4` |
| `month.mp4` | `morning.mp4` | `mother.mp4` | `night.mp4` |
| `no.mp4` | `paper.mp4` | `pencil.mp4` | `play.mp4` |
| `please.mp4` | `read.mp4` | `run.mp4` | `sad.mp4` |
| `scared.mp4` | `school.mp4` | `see.mp4` | `sick.mp4` |
| `sister.mp4` | `sit.mp4` | `sleep.mp4` | `small.mp4` |
| `sorry.mp4` | `stand.mp4` | `store.mp4` | `student.mp4` |
| `tea.mp4` | `teacher.mp4` | `thank_you.mp4` | `thirsty.mp4` |
| `time.mp4` | `tired.mp4` | `today.mp4` | `tomorrow.mp4` |
| `ugly.mp4` | `understand.mp4` | `walk.mp4` | `want.mp4` |
| `water.mp4` | `week.mp4` | `welcome.mp4` | `what.mp4` |
| `when.mp4` | `where.mp4` | `which.mp4` | `who.mp4` |
| `why.mp4` | `woman.mp4` | `work.mp4` | `write.mp4` |
| `year.mp4` | `yes.mp4` | `yesterday.mp4` |  |

## Medical / ENT signs (20 more files)

| File | File | File | File |
|---|---|---|---|
| `blood.mp4` | `breathe.mp4` | `cough.mp4` | `dizzy.mp4` |
| `ear.mp4` | `fever.mp4` | `head.mp4` | `infection.mp4` |
| `inflamation.mp4` | `mouth.mp4` | `neck.mp4` | `nose.mp4` |
| `pain.mp4` | `roatate.mp4` | `swallow.mp4` | `swelling.mp4` |
| `teeth.mp4` | `throat.mp4` | `tinnitus.mp4` | `tongue.mp4` |
