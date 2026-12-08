# Label Studio pre-labels (162 frames)

- 119 excluded "negatives" + 4 wrong-box frames + 39 incomplete labelled frames.
- Pre-filled boxes: 167 existing human boxes (no score) + 64 model suggestions (with score,
  from the 5-epoch local YOLO11n, conf >= 0.15, not overlapping an existing box). Expect
  misses and false suggestions; accept, move, delete or draw.
- Each task shows the audit note and allows brightness/contrast adjustment.

## Setup
1. `pip install label-studio`
2. Start it with local file serving rooted at the Image Data folder:
       LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \
       LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="<your copy of the dataset>/Image Data" \
       label-studio start
3. New project -> Labeling setup -> Code -> paste `labeling_config.xml`.
4. Settings -> Cloud storage -> Add source storage -> Local files, absolute path to the same
   Image Data folder (enables the /data/local-files URLs). Do not sync; just save.
5. Import `tasks.json`.
6. When done: Export -> JSON. Give the export to Claude to build canonical-v3 labels in a new folder.
