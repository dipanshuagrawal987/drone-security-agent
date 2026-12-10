# Stage B (YOLO) vs Stage A (labelled boxes): session 20190829091111 (primary)

Real drone footage of public roads (AU-AIR), 09:11:42-09:23:32. Stage A uses the dataset's own labelled boxes as a perfect detector; Stage B runs yolo26n.pt (pre-trained on COCO, not fine-tuned) on the raw frames on GPU: NVIDIA GeForce RTX 3050 Laptop GPU. Everything after detection is identical. Written by `scripts/run_auair.py --compare`.

## 1. Detector accuracy (YOLO vs the labelled boxes, frame by frame)

**By the spec's rule (IoU >= 0.5) YOLO found 6% of the labelled objects and 77% of its boxes matched a label; because AU-AIR's labels are loose, counting a hit when the YOLO box centre falls inside a label gives a fairer 7% found and 84% correct. By type (centre rule) it finds 10% of cars, 1% of people, 0% of vans, 0% of bikes; vans are never found as vans because COCO has no van class (allowing any vehicle type, 7% of labels are found). By drone height (centre rule): 13% found at 10-20 m, 4% found at over 20 m. The drone never flew below 10 m in this session.**

| Match rule | Labels | YOLO boxes | Matched | Precision | Recall |
|---|---|---|---|---|---|
| same type, IoU >= 0.5 (spec) | 6300 | 503 | 386 | 77% | 6% |
| same type, YOLO box centre inside the label | 6300 | 503 | 424 | 84% | 7% |
| same type, IoU >= 0.5 (spec), any vehicle type counts | 6300 | 503 | 396 | 79% | 6% |
| same type, YOLO box centre inside the label, any vehicle type counts | 6300 | 503 | 435 | 86% | 7% |

By type (labels of that type found; YOLO boxes of that type correct):

| Type | Labels | YOLO boxes | Precision IoU | Recall IoU | Precision centre | Recall centre |
|---|---|---|---|---|---|---|
| person | 2085 | 31 | 36% | 0% | 45% | 1% |
| car | 4034 | 470 | 80% | 9% | 87% | 10% |
| van | 141 | 0 | n/a | 0% | n/a | 0% |
| truck | 17 | 2 | 0% | 0% | 0% | 0% |
| bus | 0 | 0 | n/a | n/a | n/a | n/a |
| bike | 23 | 0 | n/a | 0% | n/a | 0% |

By drone height:

| Height | Frames | Labels | Precision IoU | Recall IoU | Precision centre | Recall centre |
|---|---|---|---|---|---|---|
| under 10 m | 0 | 0 | n/a | n/a | n/a | n/a |
| 10-20 m | 982 | 1939 | 81% | 12% | 87% | 13% |
| over 20 m | 1610 | 4361 | 71% | 3% | 80% | 4% |

## 2. Downstream agreement (same cloud pipeline on both)

**Of 19 Stage A objects, Stage B found 6, split 4 into several IDs and missed 9 entirely; per visit, it found 13 of 66 visits, split 5 and missed 48. 1 of its 7 IDs matches no Stage A object (false detections such as signs, or vehicles placed too differently to pair).**

|  | Stage A | Stage B |
|---|---|---|
| Objects (IDs) | 19 | 7 |
| Event APPEARED | 66 | 23 |
| Event APPROACHING | 12 | 2 |
| Event LEFT_VIEW | 66 | 23 |
| Event LOITER | 2 | 0 |
| Event MOVING_AWAY | 19 | 2 |
| Event STOPPED | 44 | 6 |
| Alert AFTER_HOURS_ACTIVITY | 16 | 6 |
| Alert CLOSE_APPROACH | 15 | 6 |
| Alert EDGE_BACKUP | 2 | 1 |
| Alert PERSON_LOITER | 1 | 0 |
| Alert REPEAT_APPEARANCE | 14 | 3 |
| Alert UNWATCHED_GAP | 3 | 3 |

Object matching (same type, colour equal or unknown, same frames, within max(5 m, 15% of the distance to the start point), in at least 3 frames of one visit). An object is split if any of its visits matched two or more Stage B IDs:

| Stage A type | Found by B | Split into several B IDs | Missed by B |
|---|---|---|---|
| car | 5 | 4 | 4 |
| person | 1 | 0 | 2 |
| truck | 0 | 0 | 1 |
| van | 0 | 0 | 2 |
| **all** | 6 | 4 | 9 |

Per visit (a stretch seen without a gap over 10 s): 66 Stage A visits, 13 found, 5 split, 48 missed. An ID is type + colour + a number and is re-used for a look-alike on a later visit, so visits are the fairer unit.

## 3. Colour stability

**For the median Stage A object, 69% of its detections share one colour (98% when 'unknown' readings are left out, and 46% of all readings are 'unknown'): when a colour is read it is consistent, but so many readings are 'unknown', and so many vehicles share a colour, that type + colour alone is a weak identity on this footage.**

| Stage | Objects | Median share, one colour | Same, known readings only | Objects with >= 80% agreement | Readings 'unknown' |
|---|---|---|---|---|---|
| A | 19 | 69% | 98% | 13 of 18 | 46% |
| B | 7 | 80% | 100% | 5 of 6 | 74% |

## 4. Ground-position quality

**With the calibrated pitch of 80 deg, parked objects stay within a median 0.38 m of one spot as the drone moves; the same object is placed a median 0.4 m apart by the two stages, with Stage B 0.1 m farther from the drone (YOLO's tight boxes end higher in the picture than the loose labels).**

| Measure | Value |
|---|---|
| Calibrated camera pitch | 80.0 deg |
| Field of view | 80.0 deg |
| Parked objects used for calibration | 4 |
| Parked-object spread (median) | 0.38 m |
| Reprojection error (median) | 15.6 px |
| Same object, A vs B position gap (median) | 0.4 m |
| Stage B minus Stage A distance from the drone (median) | 0.1 m |
