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
- `backup_incremental.py`: covers everything the project has made: `research/data`, `research/outputs`, the scratchpad's own
  files and its folders, all but those named in `SCRATCH_NOT`. (Until 29 December 2026 it covered only planning, notices and certificates.) What it leaves
  out is public or made again in minutes, listed in `SKIP`. `status` says what is not on Drive yet; `pack` writes 7 MB pieces, the most the
  Drive connector takes, and `pieces.txt` with one `sha256:<hex>:<path>` line each. Upload each to the Drive folder "04 Incremental"
  (`create_file`, `base64Content` set to that line, `disableConversionToGoogleType` true); above about 40 pieces, share them
  among helpers. Then list the folder with `search_files` (`'<folder id>' in ancestors and
  createdTime > '<start>'`, ordered by `modifiedTime desc`, 1,000 a page: asking by `parentId` and title returns five at a time) and run `verify <stamp> <saved listing>`, and only then `commit <stamp>`.
  The planning, notice and scratchpad files go every night; the outputs after each weekly refresh.

## Travel times

The weekly refresh writes the page's files from what these left in `research/data/travel/`. Rerun the bus part every few months
(about 15 minutes) and the roads about once a year. Method and tests: `docs/11-travel-times.md`.

```
D=research/data/travel; export PYTHONPATH=research/src
python research/src/road_net.py load density         # OS Open Roads (586 MB, https://api.os.uk/downloads/v1/products/OpenRoads/downloads) -> net.npz
python research/src/jts_load.py                      # the government's own journey times
python research/src/road_speeds.py $D/obs_car.npz $D/stations79.json      # speeds, and the test
python research/src/road_core.py && python research/src/road_core.py check
python research/src/transit_load.py bus south_west wales london south_east east_anglia east_midlands west_midlands north_east yorkshire north_west
python research/src/rail_stopgap.py $D/obs_pt.npz $D/stations79.json      # until morning_rail.npz is there
python research/src/transit_times.py                 # 6 to 10 minutes on 4 cores
python research/src/transit_test.py $D/city.npz $D/cities.json
node web/check_travel.js research/outputs/site5_live # the search in the real page, on known journeys
```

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
   the extracted `scratchpad/` files to the session scratchpad. Run `web/pack.py` for `site5_live` and `planning_link.py`
   for `applications.parquet`, which are not in the backup.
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

## Homes like these, and the view from any home

Two things live outside the main site's page because of its size limit, each on private pages of their own:

- **Homes like these** (`web/alike.html`, `web/alike.js`): search by example. Made by `alike_parts.py`, `alike_homes.py`, then `alike_pack.py`.
- **Views from the window** (`web/view.html`, `web/view.js`): four pages cut by latitude, about 925,000 drawings each. Made by `view_store.py pick`, then `write` for parts 0 to 3.

Both page scripts and `web/homes.html` hold the four addresses in `VIEWS` (first entry above the home's latitude × 100,000 wins).
The weekly refresh does **not** remake them: chances and prices in the search, and drawings for homes new to the map, stay as they
were made on 1 January 2027. A home with no drawing of its own shows the nearest one and says how far away it is.
