# Recording Trimmer

GUI for turning raw SensorLogger recordings (`data_raw_ours/<recording>/`) into
labelled CSVs in the same format as `data_raw_public`.

```bash
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt    # PySide6 + pyqtgraph
python aux_tooling/trim_tool.py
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

## Output
- **Watch data only**, like the public dataset: always built from `WristMotion.csv` (the
  Apple Watch motion stream). Phone sensors (Accelerometer, Gyroscope, Gravity,
  Orientation, Magnetometer, ...) can be viewed but are never written to the CSV. The
  dropdown labels each file *watch* or *phone*. Exporting from a phone stream is refused
  even if `export_sensor` in the config is changed.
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
- `trim_tool_config.json` holds the raw/output folders, sample rate, gap limit and file-name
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
`trim_tool.py` clears that flag on Qt's plugins right before starting, so it normally works,
but iCloud re-applies it within seconds. The permanent fix is to stop iCloud syncing the
venv. iCloud ignores names ending in `.nosync`:

```bash
deactivate 2>/dev/null
mv .venv .venv.nosync && ln -s .venv.nosync .venv
chflags -R nohidden .venv.nosync
source .venv/bin/activate      # same command as before
```
