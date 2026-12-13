# Code listing: lobster detector

The code files of the lobster detector, in the order the work runs. Click a file to read it on GitHub.
To get everything at once, [download the ZIP](https://github.com/SakshamPainuly/underwater-creature-tracking/archive/refs/heads/p4/colab-baseline.zip).

Files in `scripts/` are the commands; files in `src/` hold the logic they call.

## 1. Check the raw data and split it

| File | What it does |
|---|---|
| [`scripts/run_audit.py`](../scripts/run_audit.py) | Runs the dataset audit |
| [`scripts/run_split.py`](../scripts/run_split.py) | Creates the train, validation and test split |
| [`scripts/build_image_manifest.py`](../scripts/build_image_manifest.py) | Lists every image with its label status and split |
| [`scripts/check_raw_unchanged.py`](../scripts/check_raw_unchanged.py) | Confirms the raw data has not changed |
| [`src/dataset_audit/config.py`](../src/dataset_audit/config.py) | Dataset paths, naming rules and label policies |
| [`src/dataset_audit/scan.py`](../src/dataset_audit/scan.py) | Finds images and labels and groups them into recording sessions |
| [`src/dataset_audit/metadata.py`](../src/dataset_audit/metadata.py) | Reads the lab's spreadsheet |
| [`src/dataset_audit/split.py`](../src/dataset_audit/split.py) | Splits by whole session, so similar frames stay together |
| [`src/dataset_audit/image_manifest.py`](../src/dataset_audit/image_manifest.py) | Logic of the image list |

## 2. Build the datasets

| File | What it does |
|---|---|
| [`scripts/create_dataset_version.py`](../scripts/create_dataset_version.py) | Starts a new dataset version from an earlier one |
| [`scripts/freeze_dataset_version.py`](../scripts/freeze_dataset_version.py) | Locks a dataset version |
| [`src/dataset_audit/versioning.py`](../src/dataset_audit/versioning.py) | Protects locked versions with file hashes |
| [`scripts/unpack_image_source.py`](../scripts/unpack_image_source.py) | Unpacks delivered images into a new folder |
| [`src/dataset_audit/delivery.py`](../src/dataset_audit/delivery.py) | Logic of the unpacking |
| [`scripts/build_model_a_manifest.py`](../scripts/build_model_a_manifest.py) | Builds the 4,111-image training set |
| [`src/dataset_audit/model_a.py`](../src/dataset_audit/model_a.py) | Logic of the 4,111-image training set |
| [`scripts/check_leakage.py`](../scripts/check_leakage.py) | Checks that no test or validation image reaches training |
| [`src/dataset_audit/leakage.py`](../src/dataset_audit/leakage.py) | Logic of the leakage check |
| [`scripts/prepare_yolo_dataset.py`](../scripts/prepare_yolo_dataset.py) | Converts the data to the layout YOLO expects |
| [`src/yolo_prep/build.py`](../src/yolo_prep/build.py) | Logic of the conversion |
| [`src/yolo_prep/mixed.py`](../src/yolo_prep/mixed.py) | Conversion for the 4,111-image set |
| [`scripts/verify_yolo_dataset.py`](../scripts/verify_yolo_dataset.py) | Confirms that the training library sees every box |
| [`src/yolo_prep/verify.py`](../src/yolo_prep/verify.py) | Logic of that check |

## 3. Train

| File | What it does |
|---|---|
| [`scripts/train_yolo.py`](../scripts/train_yolo.py) | Trains a model from a settings file |
| [`src/training/train.py`](../src/training/train.py) | Training code |
| [`src/training/experiment.py`](../src/training/experiment.py) | Reads and checks the settings files |
| [`src/training/run_record.py`](../src/training/run_record.py) | Records each run: code version, data, settings and scores |
| [`scripts/register_run.py`](../scripts/register_run.py) | Adds a finished run to the registry |
| [`scripts/env_report.py`](../scripts/env_report.py) | Records the computer and software used |
| [`configs/experiments/E027_yolol_r2_lr001_wd_mixup.yaml`](../configs/experiments/E027_yolol_r2_lr001_wd_mixup.yaml) | **Settings of the final model, E027** |

## 4. Evaluate

| File | What it does |
|---|---|
| [`scripts/val_eval.py`](../scripts/val_eval.py) | Scores a model on the validation data |
| [`src/training/val_eval.py`](../src/training/val_eval.py) | Logic of the validation scoring |
| [`scripts/compare_val_eval.py`](../scripts/compare_val_eval.py) | Compares validation scores side by side |
| [`scripts/final_test_eval.py`](../scripts/final_test_eval.py) | Runs the final test of a declared model |
| [`src/training/final_test.py`](../src/training/final_test.py) | The only code that scores a lobster model on the test images |
| [`scripts/make_report.py`](../scripts/make_report.py) | Builds the E001 and E004 comparison |
| [`src/reporting/e001_e004.py`](../src/reporting/e001_e004.py) | Logic of that comparison |
| [`scripts/make_final_report.py`](../scripts/make_final_report.py) | Collects the results, tables and figures |
| [`src/reporting/final_report.py`](../src/reporting/final_report.py) | Logic of the results collection |

## 5. Interface

| File | What it does |
|---|---|
| [`scripts/start_gui.bat`](../scripts/start_gui.bat) | Starts the interface on Windows |
| [`scripts/start_gui.command`](../scripts/start_gui.command) | Starts the interface on a Mac |
| [`scripts/gui_app.py`](../scripts/gui_app.py) | The interface |
| [`scripts/gui_check.py`](../scripts/gui_check.py) | Checks that a computer can run it |
| [`src/detect/predict.py`](../src/detect/predict.py) | Runs the model on an image and formats the boxes |
| [`src/detect/models.py`](../src/detect/models.py) | Models the interface knows, with their recorded scores |
| [`src/detect/species.py`](../src/detect/species.py) | Reads the species settings |
| [`src/detect/sweet_spot.py`](../src/detect/sweet_spot.py) | The validated setting for each slider |
| [`src/detect/enhanced.py`](../src/detect/enhanced.py) | Pairs original and enhanced images |
| [`scripts/export_gui_bundle.py`](../scripts/export_gui_bundle.py) | Exports a portable copy |
| [`src/detect/bundle.py`](../src/detect/bundle.py) | Logic of the export |

## 6. Notebooks

| File | What it does |
|---|---|
| [`notebooks/colab_train_baseline.ipynb`](../notebooks/colab_train_baseline.ipynb) | First model (E001) |
| [`notebooks/colab_train_E004_enhanced.ipynb`](../notebooks/colab_train_E004_enhanced.ipynb) | Enhanced images (E004) |
| [`notebooks/kaggle_train_E007_model_a.ipynb`](../notebooks/kaggle_train_E007_model_a.ipynb) | Larger training set (E007) |
| [`notebooks/kaggle_tuning_E011_E019.ipynb`](../notebooks/kaggle_tuning_E011_E019.ipynb) | Tuning round 1 |
| [`notebooks/kaggle_tuning_round2_E020_E029.ipynb`](../notebooks/kaggle_tuning_round2_E020_E029.ipynb) | Tuning round 2, which produced E027 |
| [`notebooks/kaggle_val_eval_E027.ipynb`](../notebooks/kaggle_val_eval_E027.ipynb) | Validation of E027 |
| [`notebooks/kaggle_final_test_E027.ipynb`](../notebooks/kaggle_final_test_E027.ipynb) | Final test of E027 |

## 7. Tests

| File | What it does |
|---|---|
| [`tests/test_ids_and_labels.py`](../tests/test_ids_and_labels.py) | Session names and labels |
| [`tests/test_raw_fingerprint.py`](../tests/test_raw_fingerprint.py) | Raw-data check |
| [`tests/test_versioning.py`](../tests/test_versioning.py) | Dataset versions |
| [`tests/test_delivery.py`](../tests/test_delivery.py) | Unpacking |
| [`tests/test_model_a.py`](../tests/test_model_a.py) | 4,111-image training set |
| [`tests/test_leakage.py`](../tests/test_leakage.py) | Leakage check |
| [`tests/test_yolo_build.py`](../tests/test_yolo_build.py) | YOLO conversion |
| [`tests/test_yolo_mixed.py`](../tests/test_yolo_mixed.py) | YOLO conversion of the 4,111-image set |
| [`tests/test_training_config.py`](../tests/test_training_config.py) | Settings files |
| [`tests/test_run_record.py`](../tests/test_run_record.py) | Run records |
| [`tests/test_val_eval.py`](../tests/test_val_eval.py) | Validation scoring |
| [`tests/test_final_test.py`](../tests/test_final_test.py) | Protection of the test images |
| [`tests/test_reporting.py`](../tests/test_reporting.py) | Model comparison |
| [`tests/test_final_report.py`](../tests/test_final_report.py) | Results collection |
| [`tests/test_detect.py`](../tests/test_detect.py) | Detection code |
| [`tests/test_species.py`](../tests/test_species.py) | Species settings |

## Elsewhere in the repository

- Settings of every training run: [`configs/experiments/`](../configs/experiments)
- Recorded results of every registered run: [`experiments/`](../experiments)
- Sea slug (Tritonia) code by Anu: files with `tritonia` in their name in [`scripts/`](../scripts) and [`src/dataset_audit/`](../src/dataset_audit), and [`src/tracking/`](../src/tracking)
- Harsh's lobster and sea slug work: [`harsh/`](../harsh)
