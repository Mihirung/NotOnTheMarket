# Operations: keep-awake, backup and recovery

The cloud machine is temporary. Code lives in git; data lives under `research/data` and
`research/outputs` (git-ignored) and is backed up to the owner's Google Drive folder
"Quiet Market backup 2026-12". Secrets are never in the repo or the backup: the PlanIt
contact address (in the scratchpad's `planit_run.sh`) and the EPC key must be entered again
on a new machine.

The scripts find the session scratchpad themselves; set `QM_SCRATCH` to override.

## Nightly

- `planit_wait.sh`: run as a tracked background command during the 18:00 to 06:00 UK window.
  It starts the planning download if needed and exits when the night's 290 requests are used,
  the window closes or the download ends.
- `notices_night.sh`: reads the newest Gazette notices, once a night between 9pm and 7am UK, as its
  fair use policy asks (one request every 11 seconds, stop at a refusal). It sends nothing until a
  contact is set: one line, a company website or address, in `research/data/gazette/contact.txt`
  (git-ignored) or `GAZETTE_CONTACT`. A refused or interrupted night leaves no gap: the next read
  starts a week before the last complete one.
- `backup_incremental.py pack`: packs files under `research/data/{planning,gazette,
  gazette_bankruptcy,epc}` and the scratchpad that changed since the last backup into 7 MB
  pieces and prints one `sha256:<hex>:<path>` line per piece. Upload each piece to the Drive
  folder "04 Incremental" (Drive connector `create_file`, `base64Content` set to that line,
  `disableConversionToGoogleType` true), then run `backup_incremental.py commit <stamp>`.

## Recovery on a new machine

1. `apt-get install -y zstd`; `pip install --break-system-packages -r research/requirements.txt`
   (pandas must stay below 3).
2. List the backup folder with the Drive connector (`search_files`, 1,000 per page, folders and
   Google Docs excluded) and feed each saved result file to `restore_manifest.py`.
3. For each data part: `restore_helper.py todo <part>`, download the listed pieces with
   `download_file_content`, `restore_helper.py stage <title> <blob> ...`, then
   `restore_helper.py unpack <part>`. Unpack `planning_gazette_*` before `planning_update_*`.
   Ten parallel helpers restored all 36 GB in about 15 minutes on 24 December 2026.
4. Apply the incrementals in "04 Incremental" in date order:
   `cat incr_<stamp>.tar.zst.* | zstd -dc | tar -x -C /home/user/NotOnTheMarket`, then move
   the extracted `scratchpad/` files to the session scratchpad.
5. Fetch the ONS UPRN Directory again (public, not in the backup) and run
   `src/onsud_extract.py`; copy the LAD names file from its `Documents/` folder to
   `data/onsud/lad_names.csv`.
6. Run `backup_incremental.py baseline`, re-create `planit_run.sh` with the contact address,
   and re-enable the nightly and weekly scheduled tasks.

Not in the backup because they can be fetched again: the plot boundaries (`export_plots.py add` for Bath_and_North_East_Somerset_Council,
Bristol_City_Council, Somerset_Council, South_Gloucestershire_Council and Wiltshire_Council, then build) and the homes' addresses
(`home_address.py`, about 5 GB read, 15 minutes). The weekly refresh needs both.
The size of every plot (`data/plots`, 318 councils) is also left out: `python3 research/src/plot_area.py
research/src/inspire_councils.json` downloads and measures them again in about half an hour. The weekly refresh needs these too.
