# Data Handler

GUI for turning raw SensorLogger recordings (`data_raw_ours/<recording>/`) into
labelled CSVs in the same format as `data_raw_public`, viewing those CSVs, and hand-picking
custom train/test sets. (Formerly `trim_tool.py`.)

```bash
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt    # PySide6 + pyqtgraph
python aux_tooling/data_handler.py
```

## Workflow
1. Pick a recording on the left. Recordings marked **no watch** have an empty
   `WristMotion.csv` and can be viewed but not exported.
2. Pick any sensor CSV from the **Sensor** dropdown. The full path of the file being
   viewed is shown under it. Use the chips to show/hide plot groups.
3. Drag the white edges of the shaded band (or type Start/End) to trim. The trim is in
   `seconds_elapsed`, so it stays put when you switch sensors.
4. Choose the exercise and reps (and optionally set/weight). These are pre-filled from
   the folder name when possible (`MM-SQUAT_x6` gives SQUAT with 6 reps, `KL-SBLP-Set2` gives set 2).
   Tick **Unknown** if you don't know the rep count (the default when the name has none).
5. Check the **Data-stream check** box: green means all 13 `wristMotion_*` columns are
   filled on every row. Yellow means some sensor cells would be empty (the trim covers time
   with no watch data, or a gap in it). Empty weight/set/reps cells don't count.
6. **Save trimmed CSV** (Ctrl/Cmd+S). If the data-stream check has a warning you'll be asked to confirm.

## Phone mode (phone worn on the wrist)
For recordings where the phone was strapped to the wrist, switch **Source** (top of the
Recordings panel) from **Watch** to **Phone on wrist**. The choice is saved in the config
(`phone_mode`).
- The phone's `Gyroscope`, `Gravity`, `Accelerometer` and `Orientation` CSVs are merged into one
  stream, **PhoneWristMotion**, with exactly the same columns and units as `WristMotion.csv`.
  It's first in the Sensor dropdown and is what gets exported, so the saved CSVs have the same
  `secondsElapsed, wristMotion_* (13), weight, set, reps, activity, activityEncoded` layout as the
  watch ones.

  | wristMotion column | from | conversion |
  |---|---|---|
  | `rotationRateX/Y/Z` | `Gyroscope.csv` x/y/z | none (rad/s) |
  | `gravityX/Y/Z` | `Gravity.csv` x/y/z | m/s² → g (÷ 9.80665) |
  | `accelerationX/Y/Z` | `Accelerometer.csv` x/y/z (gravity already removed) | m/s² → g |
  | `quaternionW/X/Y/Z` | `Orientation.csv` qw/qx/qy/qz | none |

  On iOS both devices report CoreMotion device motion, so axes and signs already match the
  watch. SensorLogger only rescales acceleration and gravity to m/s². The unit is detected from
  |gravity|, and the sign is checked against the quaternion, so it isn't just assumed.
  Checked on our recordings: |gravity| = 1 g, and gravity + acceleration equals the raw phone
  accelerometer (`AccelerometerUncalibrated.csv`) to within 0.01 g.
- Phone CSVs are saved to **`data_formatted_phone/`** (`phone_output_dir`), so they never mix
  with the watch training data unless you choose to. To train on them, add that folder to
  `data_dirs` in `configs/data_split.json`. The file names follow the same template.
- Recordings without all four phone files are marked **no phone** (view only).
- The Viewer tab's **Our trimmed** source follows the mode. The Train/test split tab stays on
  the watch CSVs.
- The axes are the phone's, not the watch's. A phone strapped on differently will have
  different gravity/quaternion values for the same pose.

## Viewer tab (read-only)
The **Viewer (read-only)** tab shows either the **Public** CSVs (`data_raw_public`,
`public_data_dir` in the config) or **Our trimmed** CSVs (the output folder). Both use the
same format. Each file's exercise, set, reps and weight are read from its contents. Filter
the list by code or name (e.g. `30DBP`) and click a file to plot it. You can scroll to zoom,
drag to pan, hover for values and hide plot groups.

For **Our trimmed** files, each row shows when the source recording was made and who made it
("by MM", from the initials that start the recording's folder name). Hover a row for the full
details: the recording it came from and how far into that recording the segment starts. The
filter box matches initials too (type `KL`). A file whose title matches no recording in
`data_raw_ours` shows "by ?".

**Filters** (for viewing only; files are never changed):
- Pick **Low-pass**, **High-pass** or **Band-pass**. A spectrum of the visible columns
  appears, with the frequencies that are kept highlighted in blue.
- Set the cutoff(s) in Hz, or drag the white lines on the spectrum.
- **Show original** draws the unfiltered signal faintly (grey) behind the filtered one.
- These are *ideal* (brick-wall) filters: FFT, set every frequency bin outside the pass band
  to zero, then inverse FFT. Low-pass keeps 0 to cutoff, high-pass keeps cutoff to Nyquist
  (50 Hz for 100 Hz data), band-pass keeps From to To. High-pass also removes the constant
  offset, so gravity drops to about 0. Sharp cutoffs can cause ringing (Gibbs) near sudden
  changes.

## Train/test split tab
Builds custom training/test sets in `manual_train/` and `manual_test/` (`manual_train_dir` /
`manual_test_dir` in the config) from both our trimmed CSVs (`data_formatted`) and the public
CSVs (`data_raw_public`).
- The left list shows every CSV with its **exercise**, **when it was recorded**, set/reps/weight
  and **who recorded it** (`MM`, `KL`, ... from the source recording's folder name, or
  `Public`). Hover a row for the full details. Narrow it with the **All / Ours / Public**
  chips, the exercise dropdown, or the filter box (code, name, initials or a date like `24 Nov`).
- **Drag** files into the Train or Test bin (⇧/⌘-click to drag several), or select them and use
  **Add selected to Train/Test**. Dragging works between the bins too, and `.csv` files can be
  dropped in from Finder/Explorer.
- Bins hold **copies**; `data_formatted` and `data_raw_public` are never changed. A file can
  only be in one bin: putting it in Test takes it out of Train. In the left list, files already
  in a bin are dimmed and marked `in train` / `in test` (or hidden with **Hide files in a bin**).
- To take files out, drag them back to the left list, press Delete, or use **Remove selected**
  / **Clear…**. A bin file with no original elsewhere goes to the Trash instead of being deleted.
- Each bin shows a breakdown by exercise, recorder and date, and the bar at the bottom warns
  when an exercise is in Test but not in Train (or vice versa).
- To train on the bins, set in `splits/data_split.json`:
  `"data_dirs": ["manual_train", "manual_test"]` and `"test_groups": ["manual_test"]`.
  (Both folders are git-ignored.)

## Output
- In Watch mode (the default), output is **watch data only**, like the public dataset: built
  from `WristMotion.csv` (the Apple Watch motion stream). Raw phone sensors (Accelerometer,
  Gyroscope, Gravity, Orientation, Magnetometer, ...) can be viewed but are never exported
  directly. The dropdown labels each file *watch* or *phone*. The only phone export is the merged
  PhoneWristMotion stream in [phone mode](#phone-mode-phone-worn-on-the-wrist).
- Recordings can contain any set of sensor files. Only the 13 output fields matter. They're
  matched by name, regardless of column order, extra columns, case, `snake_case` or a
  `wristMotion_` prefix. A field that's missing is written as an empty column and flagged
  by the data-stream check. A file with only a `time` column (no `seconds_elapsed`) is
  aligned using the recording epoch in `Metadata.csv`.
- It is linearly resampled onto a uniform 100 Hz grid starting at `secondsElapsed = 0.0`.
  Quaternions are renormalised, and gaps longer than `max_gap_s` are left empty.
- Columns match `data_raw_public` exactly:
  `secondsElapsed, wristMotion_* (13), weight, set, reps, activity, activityEncoded`.
  A blank set/weight or Unknown reps is written as an empty cell.
- Default name: `DDMMYY_CODE[_W<weight>][_S<set>]_R<reps>-<segment start time>.csv`,
  e.g. `161126_SQUAT_W22_5_S2_R6-2026-11-16_12-44-28.csv`. Unknown reps gives `_RUNK`
  (`unknown_reps_token` in the config).

## Already-saved detection
- The app works out what's already saved by reading the **titles of the CSVs in the output
  folder** (`data_formatted`), so it carries over between runs. It also notices files you
  add, rename or delete in Finder/Explorer while it's open.
- Each title's `{start}` time is matched to the recording whose time span contains it.
  If two recordings overlap in time, the exercise code in the title breaks the tie. Files
  whose names don't follow `filename_template` are ignored.
- In the list, a recording shows **✓ saved** when one file came from it, and
  **⚠ saved ×N** in yellow when several did. The Export panel lists them.
- Saving from a recording that already has a file (under a different name) asks:
  - **Replace** writes the new file, then moves the old one(s) to the Trash/Recycle Bin,
    so they're recoverable. Use this when you re-trimmed the same set.
  - **Keep both** saves an extra file. Use this when one recording holds several sets.
  - **Cancel**.
  Saving under exactly the same name just asks to overwrite.

## Config files
- `data_handler_config.json` holds the raw/output folders, sample rate, gap limit and file-name
  template. **Change…** in the app updates `output_dir` here.
- `exercises.json` holds the exercise names, shortcodes, `activityEncoded` values and aliases
  for auto-detection. Edit it, then click **Reload list**.

## Checking data validity
`validate_recordings.py` sanity-checks every raw recording and every trimmed CSV. It's
read-only and never modifies data.

```bash
python aux_tooling/validate_recordings.py                    # full report
python aux_tooling/validate_recordings.py --only MM-30DBP     # just some recordings
python aux_tooling/validate_recordings.py --plots /tmp/plots  # + one diagnostic PNG each
```

For each recording it checks:
- **Timing:** about 100 Hz, with no gaps, duplicate or out-of-order samples.
- **Units:** gravity is 1 g.
- **Attitude:** the quaternion agrees with the gravity direction.
- **Physics:** `gravity + acceleration` equals the raw watch accelerometer
  (`WatchAccelerometerUncalibrated.csv`). This proves the acceleration is real and not
  damped or flattened. A small timing offset between the two streams is found and removed,
  and impact spikes are left out.
- **Movement:** how much the wrist moves compared with the public files for the same
  exercise.
- **Spikes:** impacts above 3 g, with their times, so you know what to trim.

Trimmed CSVs also get header, 100 Hz grid, empty-cell and spike checks. It exits with code 1
if anything FAILs.

The plots in both tabs now **ignore spikes when scaling the y-axis**. Before, one 10 g knock
made the rest of a recording look flat. Off-scale peaks are noted in the plot title, and the
"Ignore spikes in y-scale" checkbox turns this off.

## Troubleshooting: "Python quit unexpectedly" on macOS
If the project is inside an iCloud-synced folder (Desktop & Documents in iCloud Drive),
iCloud keeps setting the Finder *hidden* flag on files inside `.venv`. Qt skips hidden
plugin files, and when its macOS window plugin is hidden it aborts the whole process.
`data_handler.py` clears that flag on Qt's plugins right before starting, so it normally works,
but iCloud re-applies it within seconds. The permanent fix is to stop iCloud syncing the
venv. iCloud ignores names ending in `.nosync`:

```bash
deactivate 2>/dev/null
mv .venv .venv.nosync && ln -s .venv.nosync .venv
chflags -R nohidden .venv.nosync
source .venv/bin/activate      # same command as before
```

# Results Viewer

GUI for looking at training runs (`results/<stamp>/`, written by `models/train_and_test.py`)
and exporting them to PDF. Same look as the trimmer.

```bash
python aux_tooling/results_viewer.py                          # browse every run in results/
python aux_tooling/results_viewer.py results/20261127_173315  # open one run directly
```

- **Runs** list (left): newest first, with each run's best accuracy. **Open folder…** accepts
  either a folder of runs or a single run folder. The list refreshes while a training run is
  still writing files.
- The main view shows **Accuracy** (accuracy, macro/weighted F1 per model), **Data**
  (train/test windows and per-class counts), **Run parameters** (everything in the
  `data_split.json` block of `features_summary.txt`), then each model's confusion matrix
  next to its classification report.
- **Export PDF…** (Ctrl/Cmd+E) writes `<run>_report.pdf` into the run folder by default.
  Page 1 has the accuracy summary first, then the parameters and data. After that comes one
  page per model: the confusion matrix with its classification report table below it.
- Headless export (no GUI):
  `python aux_tooling/results_core.py results/<stamp> --pdf report.pdf`

The output format has changed between runs, so missing files are fine:
- No `<Model>.txt` (older runs): the matrix is still shown, and accuracy shows as "–".
- Old `<Model>_<YYYYMMDD_HHMMSS>.png` names: each file is its own entry, labelled with its time.
- Several `features_summary*.txt`: the newest is used.
- New `Key: value` lines in the summary, or new keys in the config, show up as parameters
  without any code change.
- A report without an accuracy line: accuracy is rebuilt from recall × support and marked ≈.
- Anything else (e.g. `features_cache.pkl`) is listed under the notes at the top.

The confusion-matrix *counts* are only saved inside the PNGs. The numbers on disk are the
classification reports (`<Model>.txt`).
