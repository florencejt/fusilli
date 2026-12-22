"""
Step 2 of the NACC Fusilli pipeline: trains every unimodal / tabular-tabular /
tabular-image Fusilli model on clinical + brain-volume + MRI-slice data, for either
the AD-vs-CN classification task or the MMSE regression task. 

Inputs (see README.md for how each is produced):
    - clinical table:      CLINICAL_CSV_PATH        (DATA_ROOT/00_raw_inputs)
    - brain-volume table:  BRAIN_VOLUMES_CSV_PATH   (DATA_ROOT/01_brain_volumes, from step 1)
    - MRI slices:          SLICES_BASE_DIR          (pre-extracted, shared cluster space)
    - QC-passed subjects:  GOOD_SCANS_PATH          (DATA_ROOT/00_raw_inputs)

Outputs: per-run checkpoints/figures/metrics under RESULTS_DIR, which lives under
DATA_ROOT/working/ -- separate from the curated DATA_ROOT/02_model_ready and
DATA_ROOT/03_training_runs folders.
"""

from fusilli.data import prepare_fusion_data
from fusilli.train import train_and_save_models
from fusilli.eval import ConfusionMatrix, ModelComparison, RealsVsPreds
from fusilli.utils.model_chooser import import_chosen_fusion_models
import matplotlib.pyplot as plt
from lightning.pytorch.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
import pickle
import torch.nn as nn
import pandas as pd
import numpy as np
import os
import nibabel as nib
import torch

from datetime import datetime

# Root of the self-contained data folder this pipeline reads from.
DATA_ROOT = "/cluster/project7/brain_age/Florence_MND/NACC_Fusilli_Data"

CLINICAL_CSV_PATH = f"{DATA_ROOT}/00_raw_inputs/clinical_data.csv"
BRAIN_VOLUMES_CSV_PATH = f"{DATA_ROOT}/01_brain_volumes/brain_volumes.csv"
GOOD_SCANS_PATH = f"{DATA_ROOT}/00_raw_inputs/qc_passed_subjects.txt"

# Intermediate/output paths - separate from thesis results
TABULAR_SLICE_DATA_DIR = f"{DATA_ROOT}/working/fusilli_ready_data/tabular_slice"
WITH_TEST_DATA_DIR = f"{DATA_ROOT}/working/fusilli_ready_data/with_test"
RESULTS_DIR = f"{DATA_ROOT}/working/tabular_slices_results"

# Pre-extracted 2D coronal/axial/sagittal MRI slices, produced outside this repo
# (EasyReg registration + mid-slice extraction) and read directly off the cluster
SLICES_BASE_DIR = "/cluster/project7/brain_age/xai-dementia/NACC/ad_cls/derivatives/easyreg/affine/slices"


def get_slices(clinical_data, slice_view):
    """
    Loads one 2D MRI slice per subject for the given view, restricted to subjects in
    `clinical_data` and to the QC-passed subject list at GOOD_SCANS_PATH. Each slice
    is min-max normalised to [0, 1] individually.

    Returns a dict of {subject_id: tensor} plus the list of subject IDs found, so the
    caller can align the slice order to its own dataframe's row order.
    """
    if slice_view not in ["axial", "coronal", "sagittal"]:
        raise ValueError(
            f"Invalid slice view: {slice_view}. Must be 'axial', 'coronal', or 'sagittal'."
        )

    slices_dir = f"{SLICES_BASE_DIR}/{slice_view}/"

    subject_slice_paths = {}
    for file_name in os.listdir(slices_dir):
        if file_name.endswith(".nii.gz"):
            subject_id = file_name.split("_")[0].replace("sub-", "")
            if subject_id not in subject_slice_paths:
                subject_slice_paths[subject_id] = []
            subject_slice_paths[subject_id].append(os.path.join(slices_dir, file_name))

    # Restrict to subjects that passed MRIQC + visual QC.
    good_scans = pd.read_csv(GOOD_SCANS_PATH, header=None, names=["NACCID"])
    good_scans.set_index("NACCID", inplace=True)
    print(
        f"Filtering subject_slice_paths to only include subjects in good_scans: {len(good_scans)} subjects."
    )
    subject_slice_paths = {
        sub_id: paths
        for sub_id, paths in subject_slice_paths.items()
        if sub_id in good_scans.index
    }
    print(
        f"Filtered subject_slice_paths to {len(subject_slice_paths)} subjects based on good scans."
    )

    subject_tensors = {}
    found_subjects = []

    for subject_id in clinical_data.index:
        if subject_id in subject_slice_paths:
            # Assuming one slice per subject, take the first one found.
            slice_path = subject_slice_paths[subject_id][0]

            img = nib.load(slice_path)
            img_data = img.get_fdata()
            tensor = torch.tensor(img_data, dtype=torch.float32)

            # Avoid division by zero if a slice is all black.
            tensor_min = tensor.min()
            tensor_max = tensor.max()
            if tensor_max > tensor_min:
                tensor = (tensor - tensor_min) / (tensor_max - tensor_min)

            if tensor.ndimension() == 3:
                tensor = tensor.squeeze(0)

            subject_tensors[subject_id] = tensor
            found_subjects.append(subject_id)

    return subject_tensors, found_subjects


def make_data_files(
    task,
    slice_view,
    mmse_included,
    balance_data=False,
    balance_method="undersample",
):
    """
    Builds the three Fusilli-ready input files for one task (clinical tabular1,
    brain-volume tabular2, MRI slice tensor), aligned to the same subjects in the
    same order, and writes them under TABULAR_SLICE_DATA_DIR.

    task: "AD" (binary AD-vs-CN) or "mmse" (MMSE regression, AD subjects only).
    slice_view: "axial", "coronal", or "sagittal".
    mmse_included: for task="AD", whether to additionally require a valid MMSE score
        (otherwise MMSE is dropped as a feature and subjects aren't filtered on it).
    balance_data / balance_method: for task="AD" only, whether/how to balance the
        AD vs. CN class counts (see `apply_balance_strategy`).
    """
    clinical = pd.read_csv(CLINICAL_CSV_PATH)
    clinical.set_index("NACCID", inplace=True)
    clinical.drop(
        columns=["NACCADC", "NACCMNUM", "NACCALZD", "RACE", "NACCAPOE"], inplace=True
    )

    clinical = clinical.rename(
        columns={
            "NACCMRIA": "age",
            "NACCUDSD": "AD",
            "SEX": "sex_male",
            "NACCNIHR": "race",
            "NACCNE4S": "num_alleles",
            "NACCMMSE": "mmse",
            "EDUC": "educ",
        }
    )

    # Recode NACC's missing/sentinel values to NaN.
    clinical["sex_male"] = clinical["sex_male"].replace(2, 0)
    clinical["mmse"] = clinical["mmse"].replace([-4, 88, 95, 96, 97, 98], np.nan)
    clinical["num_alleles"] = clinical["num_alleles"].replace(9, np.nan)
    clinical["educ"] = clinical["educ"].replace(99, np.nan)
    clinical["race"] = clinical["race"].replace(99, np.nan)

    if task == "AD":
        if mmse_included:
            clinical.dropna(subset=["mmse"], inplace=True)
        else:
            clinical.drop(columns=["mmse"], inplace=True)
        clinical.dropna(inplace=True)
        print("Number of AD and non-AD before balancing:")
        print(clinical["AD"].value_counts())
        if balance_data:
            clinical = apply_balance_strategy(clinical, "AD", balance_method)
            print("Number of AD and non-AD after balancing:")
            print(clinical["AD"].value_counts())
    elif task == "mmse":
        clinical = clinical[clinical["AD"] == 1]
        clinical.drop(columns=["AD"], inplace=True)
        clinical.dropna(inplace=True)
        print("Number of people in the MMSE dataset: ", len(clinical))

    clinical.sort_index(inplace=True)

    print("Shape of clinical data before slice matching:", clinical.shape)

    # Load slices, then restrict the clinical dataframe to subjects that have one, and
    # build the slice tensor in the same subject order as the (restricted) dataframe.
    subject_tensors_dict, found_subjects = get_slices(clinical, slice_view)

    original_subject_count = len(clinical)
    subjects_with_images = clinical.index.intersection(found_subjects)
    clinical = clinical.loc[subjects_with_images]
    print(
        f"Matched {len(clinical)} subjects out of {original_subject_count} with image data."
    )

    ordered_slices_list = [subject_tensors_dict[sub_id] for sub_id in clinical.index]
    slices_tensor = torch.stack(ordered_slices_list)

    # Brain volumes (SynthSeg output).
    brain_volumes = pd.read_csv(BRAIN_VOLUMES_CSV_PATH)
    brain_volumes.rename(columns={"subject": "NACCID"}, inplace=True)
    # NACCID is embedded in the SynthSeg subject string as sub-<NACCID>_<...>.
    brain_volumes["NACCID"] = brain_volumes["NACCID"].str.split("_").str[0]
    brain_volumes["NACCID"] = brain_volumes["NACCID"].str.split("-").str[1]

    brain_volumes = brain_volumes[brain_volumes["NACCID"].isin(clinical.index)]

    print("Shape of final clinical data:", clinical.shape)
    print(
        "Shape of final brain-volume data:", brain_volumes.shape
    )  # first dimension should match clinical.shape[0]
    print(
        "Shape of final imaging data:", slices_tensor.shape
    )  # first dimension should match clinical.shape[0]

    slices_tensor = slices_tensor.unsqueeze(1)
    print("Shape of slices after unsqueeze:", slices_tensor.shape)

    clinical.reset_index(inplace=True)
    clinical.rename(columns={"NACCID": "ID", task: "prediction_label"}, inplace=True)
    brain_volumes.rename(columns={"NACCID": "ID"}, inplace=True)
    brain_volumes = brain_volumes.merge(
        clinical[["ID", "prediction_label"]],
        on="ID",
        how="left",
    )
    brain_volumes.reset_index(drop=True, inplace=True)

    if not clinical["ID"].equals(brain_volumes["ID"]):
        print(clinical["ID"])
        print(brain_volumes["ID"])
        raise ValueError(
            "Clinical and brain-volume data do not have the same subjects in the same order."
        )

    print(f"Balance of {task} task:")
    if task == "AD":
        print(clinical["prediction_label"].value_counts())
    else:
        print(clinical["prediction_label"].describe())

    os.makedirs(TABULAR_SLICE_DATA_DIR, exist_ok=True)
    clinical_path = f"{TABULAR_SLICE_DATA_DIR}/clin_fusilli_{task}.csv"
    brain_volumes_path = f"{TABULAR_SLICE_DATA_DIR}/synthsegs_fusilli_{task}.csv"
    slices_path = f"{TABULAR_SLICE_DATA_DIR}/slice_fusilli_{task}.pt"

    clinical.to_csv(clinical_path, index=False)
    brain_volumes.to_csv(brain_volumes_path, index=False)
    torch.save(slices_tensor, slices_path)

    return clinical_path, slices_path, brain_volumes_path


def apply_balance_strategy(data, target_column, balance_method="undersample"):
    """
    Applies a class-balancing strategy to `data` on `target_column`.

    Parameters
    ----------
    data: pd.DataFrame
    target_column: str
    balance_method: "undersample", "oversample", or "smote"

    Returns
    -------
    pd.DataFrame, shuffled (random_state=42).
    """
    from sklearn.utils import resample
    from imblearn.over_sampling import SMOTE

    if balance_method == "undersample":
        majority_class = data[target_column].value_counts().index[0]
        minority_class = data[target_column].value_counts().index[1]

        majority_data = data[data[target_column] == majority_class]
        minority_data = data[data[target_column] == minority_class]

        majority_downsampled = resample(
            majority_data,
            replace=False,
            n_samples=len(minority_data),
            random_state=42,
        )

        balanced_data = pd.concat([majority_downsampled, minority_data])

    elif balance_method == "oversample":
        majority_class = data[target_column].value_counts().index[0]
        minority_class = data[target_column].value_counts().index[1]

        majority_data = data[data[target_column] == majority_class]
        minority_data = data[data[target_column] == minority_class]

        minority_upsampled = resample(
            minority_data,
            replace=True,
            n_samples=len(majority_data),
            random_state=42,
        )

        balanced_data = pd.concat([majority_data, minority_upsampled])

    elif balance_method == "smote":
        X = data.drop(columns=[target_column])
        y = data[target_column]

        smote = SMOTE(random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)

        balanced_data = pd.DataFrame(X_resampled, columns=X.columns)
        balanced_data[target_column] = y_resampled

    else:
        raise ValueError(f"Unknown balance method: {balance_method}")

    return balanced_data.sample(frac=1, random_state=42)  # shuffle


def split_train_test(
    task,
    tabular_csv,
    synthsegs_csv,
    slices_pt,
    test_proportion=0.2,
):
    """
    Splits the clinical/brain-volume/slice data into an 80/20 train/test split
    (stratified on `prediction_label`; MMSE is stratified on quartile bins since it's
    continuous), z-score normalises tabular columns and the slice tensor using
    train-set statistics only, and writes both splits under WITH_TEST_DATA_DIR.

    Returns the six output paths: tabular/slices/synthsegs for train, then test.
    """
    full_tabular = pd.read_csv(tabular_csv)
    full_synthsegs = pd.read_csv(synthsegs_csv)
    full_slices = torch.load(slices_pt)

    num_subjects = len(full_tabular["ID"].values)

    if len(full_slices) != num_subjects:
        raise ValueError(
            f"Mismatch: {num_subjects} subjects in tabular data but {len(full_slices)} slices"
        )

    subject_indices = np.arange(num_subjects)

    if task == "mmse":
        # Stratify the continuous MMSE score by quartile bin.
        full_tabular["prediction_label_split"] = pd.qcut(
            full_tabular["prediction_label"],
            q=4,
            labels=False,
            duplicates="drop",  # handle duplicate bin edges
        )

        train_val_indices, test_indices = train_test_split(
            subject_indices,
            test_size=test_proportion,
            stratify=full_tabular["prediction_label_split"].values,
            random_state=42,
        )

        full_tabular.drop(columns=["prediction_label_split"], inplace=True)

    else:
        train_val_indices, test_indices = train_test_split(
            subject_indices,
            test_size=test_proportion,
            stratify=full_tabular["prediction_label"].values,
            random_state=42,
        )

    train_tabular = full_tabular.iloc[train_val_indices].reset_index(drop=True)
    test_tabular = full_tabular.iloc[test_indices].reset_index(drop=True)

    print(f"Label distribution in training set ({len(train_tabular)} subjects):")
    print(train_tabular["prediction_label"].value_counts())
    print(f"Label distribution in test set ({len(test_tabular)} subjects):")
    print(test_tabular["prediction_label"].value_counts())

    train_synthsegs = full_synthsegs.iloc[train_val_indices].reset_index(drop=True)
    test_synthsegs = full_synthsegs.iloc[test_indices].reset_index(drop=True)

    train_slices = full_slices[train_val_indices]
    test_slices = full_slices[test_indices]

    os.makedirs(WITH_TEST_DATA_DIR, exist_ok=True)
    tabular_train_path = f"{WITH_TEST_DATA_DIR}/{task}_train_tabular.csv"
    slices_train_path = f"{WITH_TEST_DATA_DIR}/{task}_train_slices.pt"
    synthsegs_train_path = f"{WITH_TEST_DATA_DIR}/{task}_train_synthsegs.csv"
    tabular_test_path = f"{WITH_TEST_DATA_DIR}/{task}_test_tabular.csv"
    slices_test_path = f"{WITH_TEST_DATA_DIR}/{task}_test_slices.pt"
    synthsegs_test_path = f"{WITH_TEST_DATA_DIR}/{task}_test_synthsegs.csv"

    # Normalise tabular columns (except ID/prediction_label) using train-set mean/std.
    for column in train_tabular.columns:
        if column in ["ID", "prediction_label"]:
            continue
        if train_tabular[column].dtype == "object":
            train_tabular[column] = pd.to_numeric(
                train_tabular[column], errors="coerce"
            )
            test_tabular[column] = pd.to_numeric(test_tabular[column], errors="coerce")

        mean = train_tabular[column].mean()
        std = train_tabular[column].std()
        train_tabular[column] = (train_tabular[column] - mean) / std
        test_tabular[column] = (test_tabular[column] - mean) / std

    for column in train_synthsegs.columns:
        if column in ["ID", "prediction_label"]:
            continue
        if train_synthsegs[column].dtype == "object":
            train_synthsegs[column] = pd.to_numeric(
                train_synthsegs[column], errors="coerce"
            )
            test_synthsegs[column] = pd.to_numeric(
                test_synthsegs[column], errors="coerce"
            )

        mean = train_synthsegs[column].mean()
        std = train_synthsegs[column].std()
        train_synthsegs[column] = (train_synthsegs[column] - mean) / std
        test_synthsegs[column] = (test_synthsegs[column] - mean) / std

    # Normalise slices using train-set mean/std.
    train_slices_mean = train_slices.mean()
    train_slices_std = train_slices.std()
    train_slices = (train_slices - train_slices_mean) / train_slices_std
    test_slices = (test_slices - train_slices_mean) / train_slices_std

    print("Range of values for first train slice after normalization:")
    print(f"Min: {train_slices[0].min()}, Max: {train_slices[0].max()}")
    print("Range of values for first test slice after normalization:")
    print(f"Min: {test_slices[0].min()}, Max: {test_slices[0].max()}")

    train_tabular.to_csv(tabular_train_path, index=False)
    train_synthsegs.to_csv(synthsegs_train_path, index=False)
    torch.save(train_slices, slices_train_path)

    test_tabular.to_csv(tabular_test_path, index=False)
    test_synthsegs.to_csv(synthsegs_test_path, index=False)
    torch.save(test_slices, slices_test_path)

    print(f"Training set: {len(train_tabular)} subjects")
    print(f"Test set: {len(test_tabular)} subjects")

    return (
        tabular_train_path,
        slices_train_path,
        synthsegs_train_path,
        tabular_test_path,
        slices_test_path,
        synthsegs_test_path,
    )


def run_nacc_tabular_fusilli(
    task,
    slice_view,
    mmse_included=True,
    external_test=False,
    balance_data=False,
    balance_method="undersample",
    kfold=False,
):
    """
    Prepares the data (make_data_files -> optionally split_train_test), then trains
    and evaluates every Fusilli model in the unimodal/attention/operation families
    across tabular1 (clinical), tabular2 (brain volumes), and image (MRI slice)
    modalities -- i.e. every unimodal, tabular-tabular, and tabular-image model.
    Graph-based and subspace-based models are excluded (see `skip_models` below and
    `model_conditions["fusion_type"]`): graph models can't be evaluated on a held-out
    test set in this version of Fusilli, which is also why they're absent here.

    task: "AD" or "mmse". slice_view: "axial"/"coronal"/"sagittal".
    external_test: if True, holds out a test set (see split_train_test) and evaluates
        on it in addition to the validation set.
    balance_data/balance_method: AD-only class balancing, see apply_balance_strategy.
    kfold: if True, trains with 5-fold cross-validation (batch_size=16) instead of a
        single train/val split (batch_size=32) -- this is what the thesis calls the
        "cross-validation on the training set" scheme used for the AD task, versus
        the plain train/val/test split used for the MMSE task.

    Writes checkpoints/figures/metrics under RESULTS_DIR.
    """
    today = datetime.today().strftime("%Y-%m-%d-%H-%M-%S")

    tab1_path, slices_path, synthsegs_path = make_data_files(
        task,
        slice_view=slice_view,
        mmse_included=mmse_included,
        balance_data=balance_data,
        balance_method=balance_method,
    )

    if external_test:
        (
            tab1_path,
            slices_path,
            synthsegs_path,
            tab1_path_test,
            slices_path_test,
            synthsegs_path_test,
        ) = split_train_test(task, tab1_path, synthsegs_path, slices_path)

    data_paths = {
        "tabular1": tab1_path,  # clinical
        "tabular2": synthsegs_path,  # brain volumes
        "image": slices_path,
    }
    print("Data paths: ", data_paths)

    if external_test:
        external_test_data_paths = {
            "tabular1": tab1_path_test,
            "tabular2": synthsegs_path_test,
            "image": slices_path_test,
        }
        print("External test data paths: ", external_test_data_paths)

    run_name = f"{today}_{slice_view}_{task}"
    if balance_data:
        run_name = f"{today}_balanced_{balance_method}_{slice_view}_{task}"

    output_paths = {
        "checkpoints": f"{RESULTS_DIR}/{run_name}/checkpoints",
        "losses": f"{RESULTS_DIR}/{run_name}/losses",
        "figures": f"{RESULTS_DIR}/{run_name}/figures",
    }
    os.makedirs(f"{output_paths['figures']}/individual", exist_ok=True)

    # unimodal + tabular-tabular + tabular-image models, across all three modalities.
    model_conditions = {
        "modality_type": [
            "tabular1",
            "tabular2",
            "image",
            "tabular_image",
            "tabular_tabular",
        ],
        "fusion_type": ["unimodal", "attention", "operation"],
    }

    image_downsample_size = None

    if task == "AD":
        prediction_task = "binary"
        metrics = ["balanced_accuracy", "auroc", "f1", "recall", "precision"]
        modified_early_stopping_callback = EarlyStopping(
            monitor="val_loss",
            min_delta=0.00,
            patience=8,
            verbose=False,
            mode="min",
        )
        graph_func = ConfusionMatrix.from_final_val_data
        graph_func_ext = ConfusionMatrix.from_new_data

    elif task == "mmse":
        prediction_task = "regression"
        metrics = ["mae", "mse", "r2"]
        modified_early_stopping_callback = EarlyStopping(
            monitor="val_loss",
            min_delta=0,
            patience=5,
            verbose=False,
            mode="min",
        )
        graph_func = RealsVsPreds.from_final_val_data
        graph_func_ext = RealsVsPreds.from_new_data

    num_tab1_features = pd.read_csv(tab1_path).shape[1] - 2
    num_tab2_features = pd.read_csv(synthsegs_path).shape[1] - 2
    print("Tabular 1 features: ", pd.read_csv(tab1_path).columns)
    print("Tabular 2 features: ", pd.read_csv(synthsegs_path).columns)
    print(
        "unique prediction_label values in synthsegs_path: ",
        pd.read_csv(synthsegs_path)["prediction_label"].unique(),
    )

    # Custom layer sizes are defined for reference but not applied below
    # (layer_mods is reset to None before training) -- Fusilli's default layer sizes
    # were used for every reported result.
    layer_mods = {
        "all": {
            "mod1_layers": nn.ModuleDict(
                {
                    "layer 1": nn.Sequential(
                        nn.Linear(num_tab1_features, 64), nn.ReLU()
                    ),
                    "layer 2": nn.Sequential(nn.Linear(64, 32), nn.ReLU()),
                }
            ),
            "mod2_layers": nn.ModuleDict(
                {
                    "layer 1": nn.Sequential(
                        nn.Linear(num_tab2_features, 64), nn.ReLU()
                    ),
                    "layer 2": nn.Sequential(nn.Linear(64, 32), nn.ReLU()),
                }
            ),
            "img_layers": nn.ModuleDict(
                {
                    "layer 1": nn.Sequential(
                        nn.Conv2d(1, 16, kernel_size=(3, 3), padding=1),
                        nn.ReLU(),
                        nn.MaxPool2d((2, 2)),
                    ),
                    "layer 2": nn.Sequential(
                        nn.Conv2d(16, 32, kernel_size=(3, 3), padding=1),
                        nn.ReLU(),
                        nn.MaxPool2d((2, 2)),
                    ),
                }
            ),
        },
    }
    layer_mods = None

    fusion_models = import_chosen_fusion_models(
        model_conditions,
        skip_models=["AttentionWeightedGNN", "EdgeCorrGNN", "MCVAE_tab"],
    )

    trained_models = {}

    for model in fusion_models:
        model_name = model.__name__

        if kfold:
            modified_early_stopping_callback = None

            data_module = prepare_fusion_data(
                prediction_task=prediction_task,
                fusion_model=model,
                data_paths=data_paths,
                output_paths=output_paths,
                batch_size=16,
                kfold=True,
                num_folds=5,
                layer_mods=layer_mods,
                image_downsample_size=image_downsample_size,
                own_early_stopping_callback=modified_early_stopping_callback,
            )
        else:
            data_module = prepare_fusion_data(
                prediction_task=prediction_task,
                fusion_model=model,
                data_paths=data_paths,
                output_paths=output_paths,
                batch_size=32,
                kfold=False,
                layer_mods=layer_mods,
                image_downsample_size=image_downsample_size,
                own_early_stopping_callback=modified_early_stopping_callback,
            )

        trained_model = train_and_save_models(
            data_module=data_module,
            fusion_model=model,
            enable_checkpointing=external_test,  # save the best checkpoint if there's an external test
            metrics_list=metrics,
            layer_mods=layer_mods,
            new_optimiser={"learning rate": 0.0001},
            training_modifications={"accelerator": "gpu", "devices": 1},
        )

        # Validation-set evaluation plot.
        validation_figure = graph_func(trained_model)
        if prediction_task == "regression":
            pickle.dump(
                validation_figure,
                open(
                    f"{output_paths['figures']}/individual/{model_name}_realspreds_validation.pickle",
                    "wb",
                ),
            )
            plt.savefig(
                f"{output_paths['figures']}/individual/{model_name}_realspreds_validation.png"
            )
        else:
            pickle.dump(
                validation_figure,
                open(
                    f"{output_paths['figures']}/individual/{model_name}_confusion_matrix_validation.pickle",
                    "wb",
                ),
            )
            plt.savefig(
                f"{output_paths['figures']}/individual/{model_name}_confusion_matrix_validation.png"
            )

        if external_test:
            external_test_figure = graph_func_ext(
                model_list=trained_model,
                output_paths=output_paths,
                test_data_paths=external_test_data_paths,
                layer_mods=layer_mods,
                image_downsample_size=image_downsample_size,
                training_modifications={
                    "accelerator": "gpu",
                    "devices": 1,
                },
            )
            if prediction_task == "regression":
                pickle.dump(
                    external_test_figure,
                    open(
                        f"{output_paths['figures']}/individual/{model_name}_realspreds_external_test.pickle",
                        "wb",
                    ),
                )
                plt.savefig(
                    f"{output_paths['figures']}/individual/{model_name}_realspreds_external_test.png"
                )
            else:
                pickle.dump(
                    external_test_figure,
                    open(
                        f"{output_paths['figures']}/individual/{model_name}_confusion_matrix_external_test.pickle",
                        "wb",
                    ),
                )
                plt.savefig(
                    f"{output_paths['figures']}/individual/{model_name}_confusion_matrix_external_test.png"
                )

        trained_models[model_name] = trained_model
        plt.close("all")

    # Compare all models on the validation set.
    comparison_fig, metrics_val = ModelComparison.from_final_val_data(trained_models)
    pickle.dump(
        comparison_fig,
        open(f"{output_paths['figures']}/model_comparison_validation.pickle", "wb"),
    )
    plt.savefig(f"{output_paths['figures']}/model_comparison_validation.png")
    metrics_val.to_csv(f"{output_paths['figures']}/metrics_validation.csv", index=True)

    if external_test:
        comparison_fig_ext, metrics_test, test_reals, test_preds, test_logits = (
            ModelComparison.from_new_data(
                trained_models,
                output_paths=output_paths,
                test_data_paths=external_test_data_paths,
                layer_mods=layer_mods,
                image_downsample_size=image_downsample_size,
            )
        )
        pickle.dump(
            comparison_fig_ext,
            open(
                f"{output_paths['figures']}/model_comparison_external_test.pickle", "wb"
            ),
        )
        plt.savefig(f"{output_paths['figures']}/model_comparison_external_test.png")
        metrics_test.to_csv(
            f"{output_paths['figures']}/metrics_external_test.csv", index=True
        )
        np.save(f"{output_paths['figures']}/test_reals.npy", test_reals)
        np.save(f"{output_paths['figures']}/test_preds.npy", test_preds)
        np.save(f"{output_paths['figures']}/test_logits.npy", test_logits)

    plt.close("all")


if __name__ == "__main__":

    # MMSE regression: coronal slice, plain 80/20 train/test split (no k-fold, no
    # class balancing -- MMSE is continuous).
    run_nacc_tabular_fusilli(
        "mmse",
        mmse_included=False,
        external_test=True,
        slice_view="coronal",
        balance_data=False,
        kfold=False,
    )

    # AD vs. CN classification: coronal slice, 5-fold cross-validation on the training
    # set, with the majority (CN) class undersampled to balance AD vs. CN.
    run_nacc_tabular_fusilli(
        "AD",
        mmse_included=False,
        external_test=True,
        slice_view="coronal",
        balance_data=True,
        balance_method="undersample",
        kfold=True,
    )
