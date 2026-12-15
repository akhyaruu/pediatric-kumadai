"""
Helpers for running the training in a Kaggle notebook (pediatric-kumadai.ipynb).

The preprocessed data (results of prepare_data.py, made locally) are uploaded as a private Kaggle dataset that
contains the folders
    preprocessed_400/                         images, cropped and resized
    dicts_diagnosis/imputed/final/            app_data_train, app_data_test (data dictionaries)
Kaggle mounts the dataset read-only under /kaggle/input. Outputs are written to /kaggle/working.
"""

import os
import re

# Deterministic cuBLAS for the LSTM. Must be set before CUDA is used.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import platform
import sys

KAGGLE_INPUT = "/kaggle/input"
KAGGLE_WORKING = "/kaggle/working"
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

RESNET_FILE = "resnet18-5c106cde.pth"
RESNET_URL = "https://download.pytorch.org/models/" + RESNET_FILE

IMAGES_DIR = "preprocessed_400"
DICT_TRAIN = os.path.join("dicts_diagnosis", "imputed", "final", "app_data_train")
DICT_TEST = os.path.join("dicts_diagnosis", "imputed", "final", "app_data_test")


def on_kaggle():
    return os.path.isdir(KAGGLE_INPUT) and os.path.isdir(KAGGLE_WORKING)


def find_data(input_root=KAGGLE_INPUT):
    """
    Search input_root for the images folder and the train/test data dictionaries, wherever they are inside the
    Kaggle dataset.
    """
    found = {"images": [], "dict_file": [], "dict_file_test": []}
    similar = []
    for dirpath, dirnames, filenames in os.walk(input_root, followlinks=True):
        if os.path.basename(dirpath) == IMAGES_DIR:
            found["images"].append(dirpath)
            dirnames[:] = []  # skip the images
            continue
        for name in filenames:
            path = os.path.join(dirpath, name)
            if path.endswith(os.sep + DICT_TRAIN):
                found["dict_file"].append(path)
            elif path.endswith(os.sep + DICT_TEST):
                found["dict_file_test"].append(path)
            elif name.startswith("app_data"):
                similar.append(path)

    problems = []
    for key, what in [("images", f"folder '{IMAGES_DIR}'"), ("dict_file", DICT_TRAIN), ("dict_file_test", DICT_TEST)]:
        if len(found[key]) == 0:
            problems.append(f"{what} not found under {input_root}")
        elif len(found[key]) > 1:
            problems.append(f"{what} found more than once: {found[key]}")
    if problems:
        if similar:
            problems.append("Files named app_data* that were found:\n  " + "\n  ".join(sorted(similar)))
        raise FileNotFoundError(
            "\n".join(problems) + "\nAdd the preprocessed dataset to the notebook (Add Input) and check its folders."
        )

    paths = {key: values[0] for key, values in found.items()}
    paths["test_images"] = paths["images"]
    return paths


def ensure_resnet_weights(model_directory=os.path.join(PROJECT_DIR, "pretrained_models")):
    """Make sure the ResNet-18 weights used by the encoder exist, and download them if missing (needs Internet)."""
    path = os.path.join(model_directory, "resnet", RESNET_FILE)
    if os.path.exists(path):
        print(f"ResNet-18 weights: {path}")
        return path
    import torch

    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"ResNet-18 weights missing, downloading {RESNET_URL}")
    torch.hub.download_url_to_file(RESNET_URL, path)
    return path


def kaggle_overrides(data_paths, run_name, output_root=os.path.join(KAGGLE_WORKING, "runs")):
    """Config overrides: data from the Kaggle dataset, logs/checkpoints in /kaggle/working/runs/<run_name>."""
    overrides = dict(data_paths)
    overrides["log_directory"] = os.path.join(output_root, run_name)
    return overrides


def print_environment():
    import torch

    print(f"python {platform.python_version()} ({sys.executable})")
    print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}, {props.total_memory / 2 ** 30:.1f} GiB, compute capability {props.major}.{props.minor}")
    else:
        print("GPU: not available (Kaggle: Settings > Accelerator > GPU)")


def summarize(results_per_seed, metrics=("t_auroc", "t_aupr"), concept_metric="auroc", per_concept=False):
    """
    Table of the test metrics per seed, plus their mean and standard deviation over seeds. The concept metric
    (default AUROC) is averaged over all concepts (c0, c1, ...) into c_mean_<metric>. NaN concepts (only one class
    in the test set) are left out of that mean. per_concept=True also adds the column of every concept.
    """
    import numpy as np
    import pandas as pd

    rows = {}
    for seed, res in results_per_seed.items():
        if res is None:
            continue
        concepts = sorted({k.split("_")[0] for k in res if re.fullmatch(r"c\d+_" + concept_metric, k)},
                          key=lambda c: int(c[1:]))
        values = [res[f"{c}_{concept_metric}"] for c in concepts]
        row = {m: res.get(m) for m in metrics}
        row[f"c_mean_{concept_metric}"] = float(np.nanmean(values)) if values else np.nan
        if per_concept:
            row.update({f"{c}_{concept_metric}": v for c, v in zip(concepts, values)})
        rows[seed] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "seed"
    if len(table) > 1:
        table.loc["mean"] = table.mean()
        table.loc["std"] = table.iloc[:-1].std(ddof=1)
    return table


def compare_runs(results_per_run, **kwargs):
    """
    One row per run (e.g. per config): mean of each test metric over seeds, with the standard deviation in
    parentheses when there is more than one seed.
    """
    import pandas as pd

    rows = {}
    for run, results_per_seed in results_per_run.items():
        table = summarize(results_per_seed, **kwargs)
        if "mean" in table.index:
            rows[run] = {m: f"{table.loc['mean', m]:.3f} ({table.loc['std', m]:.3f})" for m in table.columns}
        else:
            rows[run] = {m: f"{table[m].iloc[0]:.3f}" for m in table.columns}
    comparison = pd.DataFrame.from_dict(rows, orient="index").fillna("-")
    comparison.index.name = "run"
    return comparison


def save_table(table, path):
    """
    Save a table as <path>.csv (comma-separated, for pandas) and as <path>.xlsx. Excel with a regional setting that
    uses a semicolon as list separator (e.g. Indonesian) puts a comma-separated CSV in a single column. The .xlsx
    opens with one value per cell.
    """
    import pandas as pd

    table.to_csv(path + ".csv")
    numeric = table.copy()
    for col in numeric.columns:
        try:
            numeric[col] = pd.to_numeric(numeric[col])
        except (ValueError, TypeError):
            pass
    try:
        numeric.to_excel(path + ".xlsx")
    except ImportError:
        print("openpyxl is not installed; only the .csv was written")
