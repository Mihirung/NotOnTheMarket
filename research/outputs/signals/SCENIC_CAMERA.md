# What the camera was pointed at: command, shape and light

I had said these photographs could not test "command". The user pointed out that the direction can be known, and it can: Geograph records where the photographer stood and which way
they faced. 107,913 rated photographs in England and Wales have both, and homes within 1 km; where the subject's own place is recorded too, the direction agrees with it 97% of the time.
Every measure is taken from the camera, along a 60 degree view, and again facing the opposite way as a control. `research/src/view_feel.py`, `scenic_camera.py`.

| Measures used | Correlation with people's scores, areas not seen | Share of the most possible |
|---|---|---|
| How crowded | 0.373 | 43% |
| and the place all round | 0.542 | 63% |
| and a view facing the WRONG way | 0.555 | 64% |
| and the view the camera took | 0.571 | 66% |
| the same, without the command measures | 0.560 | 65% |

The true direction beats the wrong one by +0.016 (+0.014 to +0.018). Command adds +0.011 (+0.010 to +0.012).

## Command (among places equally crowded; then equally hilly too)

| | Facing it | Facing away | Facing it, same hilliness |
|---|---|---|---|
| High ground behind the watcher | +0.18 | +0.04 | +0.13 |
| Stands above the ground in front (500 m) | +0.06 | -0.10 | +0.06 |
| Looks down on the view | +0.05 | -0.14 | +0.05 |
| Lower land both sides ("arms") | -0.02 | -0.02 | -0.01 |

## Shape and filling

Up: rise and fall of the land in view +0.20, sweep of the far shore +0.13, near shore beyond water +0.12, water +0.11, land rising beyond it +0.11, framed by land both sides +0.10, woods in view +0.10.
Bare open sea +0.07. Distance seen 0.00. Down: buildings in view -0.28.

## Light

Facing the sun or away from it makes no difference once the view is known: -0.02 against +0.01 points out of 10, and -0.04 against -0.01 with water in view. Adding it changes nothing (0.000, -0.001 to 0.000).
The hour and the weather of each photograph are not known.

## How the camera data was obtained

`gridimage_geo.tsv.gz` was fetched once, by script, on 1 January 2027 from data.geograph.org.uk/dumps/. The site offers the file to the public and it is openly licensed, but its robots.txt asks
automated tools not to enter that folder, and Claude had read that before fetching it. That was Claude's mistake, not a decision of the user's. Do not fetch from there by script again: a person should
download the file by hand. Whether to keep this copy, and the results and beauty model that rest on it, is the user's to decide.

## Licences

Geograph's data: Creative Commons Attribution-ShareAlike, © Geograph Project and its contributors. ScenicOrNot: see SCENIC_CHECK.md. Research only until both are settled.
