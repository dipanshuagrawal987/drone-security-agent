# Stage B (YOLO) vs Stage A (labelled boxes): session 20190905142119 (secondary)

Real drone footage of public roads (AU-AIR), 14:22:21-14:33:28. Stage A uses the dataset's own labelled boxes as a perfect detector; Stage B runs yolo26n.pt (pre-trained on COCO, not fine-tuned) on the raw frames on GPU: NVIDIA GeForce RTX 3050 Laptop GPU. Everything after detection is identical. Written by `scripts/run_auair.py --compare`.

## 1. Detector accuracy (YOLO vs the labelled boxes, frame by frame)

**By the spec's rule (IoU >= 0.5) YOLO found 19% of the labelled objects and 28% of its boxes matched a label; because AU-AIR's labels are loose, counting a hit when the YOLO box centre falls inside a label gives a fairer 39% found and 58% correct. By type (centre rule) it finds 44% of cars, 42% of trucks, 25% of people, 3% of buses, 1% of bikes, 0% of vans; vans are never found as vans because COCO has no van class (allowing any vehicle type, 46% of labels are found). By drone height (centre rule): 48% found at 10-20 m, 35% found at over 20 m. The drone never flew below 10 m in this session.**

| Match rule | Labels | YOLO boxes | Matched | Precision | Recall |
|---|---|---|---|---|---|
| same type, IoU >= 0.5 (spec) | 17528 | 11873 | 3297 | 28% | 19% |
| same type, YOLO box centre inside the label | 17528 | 11873 | 6872 | 58% | 39% |
| same type, IoU >= 0.5 (spec), any vehicle type counts | 17528 | 11873 | 4078 | 34% | 23% |
| same type, YOLO box centre inside the label, any vehicle type counts | 17528 | 11873 | 8094 | 68% | 46% |

By type (labels of that type found; YOLO boxes of that type correct):

| Type | Labels | YOLO boxes | Precision IoU | Recall IoU | Precision centre | Recall centre |
|---|---|---|---|---|---|---|
| person | 480 | 225 | 17% | 8% | 52% | 25% |
| car | 14055 | 9239 | 31% | 20% | 67% | 44% |
| van | 1306 | 0 | n/a | 0% | n/a | 0% |
| truck | 1321 | 2249 | 19% | 33% | 24% | 42% |
| bus | 31 | 156 | 1% | 3% | 1% | 3% |
| bike | 335 | 4 | 0% | 0% | 75% | 1% |

By drone height:

| Height | Frames | Labels | Precision IoU | Recall IoU | Precision centre | Recall centre |
|---|---|---|---|---|---|---|
| under 10 m | 0 | 0 | n/a | n/a | n/a | n/a |
| 10-20 m | 1098 | 5935 | 28% | 23% | 58% | 48% |
| over 20 m | 1864 | 11593 | 28% | 17% | 58% | 35% |

## 2. Downstream agreement (same cloud pipeline on both)

**Of 79 Stage A objects, Stage B found 20, split 38 into several IDs and missed 21 entirely; per visit, it found 138 of 440 visits, split 86 and missed 216. 7 of its 45 IDs match no Stage A object (false detections such as signs, or vehicles placed too differently to pair).**

|  | Stage A | Stage B |
|---|---|---|
| Objects (IDs) | 79 | 45 |
| Event APPEARED | 440 | 259 |
| Event APPROACHING | 247 | 157 |
| Event LEFT_VIEW | 440 | 259 |
| Event MOVING_AWAY | 250 | 159 |
| Event STOPPED | 23 | 16 |
| Alert REPEAT_APPEARANCE | 68 | 34 |

Object matching (same type, colour equal or unknown, same frames, within max(5 m, 15% of the distance to the start point), in at least 3 frames of one visit). An object is split if any of its visits matched two or more Stage B IDs:

| Stage A type | Found by B | Split into several B IDs | Missed by B |
|---|---|---|---|
| bike | 0 | 0 | 3 |
| car | 7 | 32 | 6 |
| person | 2 | 0 | 3 |
| truck | 11 | 6 | 0 |
| van | 0 | 0 | 9 |
| **all** | 20 | 38 | 21 |

Per visit (a stretch seen without a gap over 10 s): 440 Stage A visits, 138 found, 86 split, 216 missed. An ID is type + colour + a number and is re-used for a look-alike on a later visit, so visits are the fairer unit.

## 3. Colour stability

**For the median Stage A object, 65% of its detections share one colour (93% when 'unknown' readings are left out, and 55% of all readings are 'unknown'): when a colour is read it is consistent, but so many readings are 'unknown', and so many vehicles share a colour, that type + colour alone is a weak identity on this footage.**

| Stage | Objects | Median share, one colour | Same, known readings only | Objects with >= 80% agreement | Readings 'unknown' |
|---|---|---|---|---|---|
| A | 79 | 65% | 93% | 55 of 79 | 55% |
| B | 45 | 71% | 95% | 30 of 44 | 51% |

## 4. Ground-position quality

**With the calibrated pitch of 25 deg, parked objects stay within a median 6.42 m of one spot as the drone moves; the same object is placed a median 1.6 m apart by the two stages, with Stage B 1.1 m farther from the drone (YOLO's tight boxes end higher in the picture than the loose labels).**

| Measure | Value |
|---|---|
| Calibrated camera pitch | 25.0 deg |
| Field of view | 80.0 deg |
| Parked objects used for calibration | 54 |
| Parked-object spread (median) | 6.42 m |
| Reprojection error (median) | 12.9 px |
| Same object, A vs B position gap (median) | 1.6 m |
| Stage B minus Stage A distance from the drone (median) | 1.1 m |
