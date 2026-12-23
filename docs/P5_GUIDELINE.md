# P5 labelling guideline

One page, written before labelling; the rules added while labelling are listed in `docs/DECISIONS.md` (P5). Tool: `labelling/handlabel/frame_tool.py`. Example frames from the validation set, the image beside its label (blue road, green ego, magenta opposite), are in `docs/p5_examples/`:
narrow two-way street (#1), car on the wrong side (#11), far carriageway beyond a divider (#3), divided road with no opposite lane (#17), night headlights beyond a median (#85), and a junction with a turn (#31).

## Road (layer 1, polygons)

- **Road** is the paved or compacted carriageway that vehicles drive on, in both directions, including junction areas and the cross road at a junction.
- A **paved shoulder** outside the edge line is road: vehicles use it.
- **Not road:** mud or gravel shoulders, footpaths, kerbs, medians and dividers, parking bays off the carriageway, fuel-station forecourts, buildings, sky.
- Draw around the carriageway as far as it is visible, up to where it meets the horizon. If a median splits the road, draw one polygon per carriageway (`n` starts a new polygon).
- Do **not** cut around vehicles, people or animals on the road: draw the road under them. They are ignored when scoring (red outlines in the tool).
- An unpaved road that is clearly the carriageway (compacted, with wheel tracks, no paved alternative) is road. So is a compacted strip beside the paving that traffic is using as a lane, when your car is driving along it.

## Ego (layer 2, clicks)

- **Ego** is the strip the car actually drives next: the **driven path**, not the lane centre (P1 decision).
- Click the centre of the car's path from near to far, as far as you can follow it. The white cross is where the car is now. Press `f` for the view 2 s later to see where the car went.
- The tool gives the path the vehicle width on the road (1.8 m). Do not try to draw the width yourself.
- If the car is stopped or creeping and the path is not visible, follow where it goes in the 2 s view. If you cannot tell, skip the frame.

## Opposite lane (layer 3, polygons)

- **Opposite lane** is the road that carries oncoming traffic. India drives on the left, so it is on the right.
  - Undivided road: the carriageway right of the centreline (the centre marking; when there is none, the midpoint between the two road edges). This includes narrow two-way streets with no markings, even when the car drives in the middle.
  - Divided road: the far carriageway beyond the median, as much of it as is visible.
  - One-way road, or the other side is not visible: draw nothing.
  - Which side is which comes from the road, not from where the car is. On a two-lane road with a centre line, everything right of the line is opposite, **even when the car is in it** (overtaking or on the wrong side): the ego path then lies inside the opposite lane. If unsure which way a lane runs, look at the vehicles in it: fronts, windscreens and riders' faces mean oncoming; tail lights and number-plate panels mean going your way.
- Draw it whether or not a vehicle is on it. It is part of the road: the tool counts it as road automatically, so the road polygon may stop at the median.

## Oncoming traffic flag (`o`)

- Turn it on if at least one vehicle is coming toward the car on the road (on either side, including the far carriageway beyond a median). Parked vehicles and crossing traffic do not count.
- At night, white headlights pointing at the camera are an oncoming vehicle, even when only the glare is visible; red lights are traffic going your way.

## Skip (`k`, give the reason)

- No road visible; car park, indoor scene, or a private driveway or drop-off (hotel, mall, fuel station); view blocked (wiper, glare, a vehicle filling the frame); frame too blurred to see the road edges.
- A skip is replaced by the next frame of the same condition in draw order. Never skip a frame because it is hard but readable: hard frames are the point of a test set.

## Consistency

- Label at the frame's full size and take the time each frame needs. When unsure where a road edge is, put it where a car could drive.
- Do not look at earlier labels while relabelling the agreement frames.
