###
# Modified version of the PASTIS-HD dataset
# original code https://github.com/gastruc/OmniSat/blob/main/src/data/Pastis.py
###

import json
import os
from datetime import datetime

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import torch
from einops import rearrange
from huggingface_hub import snapshot_download

from pangaea.datasets.base import RawGeoFMDataset

_HF_REVISION = "094ef818db3e826ac5ed611cd2ca11106fac7ed3"  # IGNF/PASTIS-HD


def prepare_dates(date_dict, reference_date):
    """Date formating."""
    if type(date_dict) is str:
        date_dict = json.loads(date_dict)
    d = pd.DataFrame().from_dict(date_dict, orient="index")
    d = d[0].apply(
        lambda x: (
            datetime(int(str(x)[:4]), int(str(x)[4:6]), int(str(x)[6:]))
            - reference_date
        ).days
    )
    return torch.tensor(d.values)


def split_image(image_tensor, nb_split, id):
    """
    Split the input image tensor into four quadrants based on the integer i.
    To use if Pastis data does not fit in your GPU memory.
    Returns the corresponding quadrant based on the value of i
    """
    if nb_split == 1:
        return image_tensor
    i1 = id // nb_split
    i2 = id % nb_split
    height, width = image_tensor.shape[-2:]
    half_height = height // nb_split
    half_width = width // nb_split
    if image_tensor.dim() == 4:
        return image_tensor[
            :,
            :,
            i1 * half_height : (i1 + 1) * half_height,
            i2 * half_width : (i2 + 1) * half_width,
        ].float()
    if image_tensor.dim() == 3:
        return image_tensor[
            :,
            i1 * half_height : (i1 + 1) * half_height,
            i2 * half_width : (i2 + 1) * half_width,
        ].float()
    if image_tensor.dim() == 2:
        return image_tensor[
            i1 * half_height : (i1 + 1) * half_height,
            i2 * half_width : (i2 + 1) * half_width,
        ].float()


class Pastis(RawGeoFMDataset):
    def __init__(
        self,
        split: str,
        dataset_name: str,
        multi_modal: bool,
        multi_temporal: int,
        root_path: str,
        classes: list,
        num_classes: int,
        ignore_index: int,
        img_size: int,
        bands: dict[str, list[str]],
        distribution: list[int],
        data_mean: dict[str, list[str]],
        data_std: dict[str, list[str]],
        data_min: dict[str, list[str]],
        data_max: dict[str, list[str]],
        download_url: str,
        auto_download: bool,
    ):
        """Initialize the PASTIS dataset.

        Args:
            split (str): split of the dataset (train, val, test).
            dataset_name (str): dataset name.
            multi_modal (bool): if the dataset is multi-modal.
            multi_temporal (int): number of temporal frames.
            root_path (str): root path of the dataset.
            classes (list): classes of the dataset.
            num_classes (int): number of classes.
            ignore_index (int): index to ignore for metrics and loss.
            img_size (int): size of the image.
            bands (dict[str, list[str]]): bands of the dataset.
            distribution (list[int]): class distribution.
            data_mean (dict[str, list[str]]): mean for each band for each modality.
            Dictionary with keys as the modality and values as the list of means.
            e.g. {"s2": [b1_mean, ..., bn_mean], "s1": [b1_mean, ..., bn_mean]}
            data_std (dict[str, list[str]]): str for each band for each modality.
            Dictionary with keys as the modality and values as the list of stds.
            e.g. {"s2": [b1_std, ..., bn_std], "s1": [b1_std, ..., bn_std]}
            data_min (dict[str, list[str]]): min for each band for each modality.
            Dictionary with keys as the modality and values as the list of mins.
            e.g. {"s2": [b1_min, ..., bn_min], "s1": [b1_min, ..., bn_min]}
            data_max (dict[str, list[str]]): max for each band for each modality.
            Dictionary with keys as the modality and values as the list of maxs.
            e.g. {"s2": [b1_max, ..., bn_max], "s1": [b1_max, ..., bn_max]}
            download_url (str): url to download the dataset.
            auto_download (bool): whether to download the dataset automatically.
        """
        super(Pastis, self).__init__(
            split=split,
            dataset_name=dataset_name,
            multi_modal=multi_modal,
            multi_temporal=multi_temporal,
            root_path=root_path,
            classes=classes,
            num_classes=num_classes,
            ignore_index=ignore_index,
            img_size=img_size,
            bands=bands,
            distribution=distribution,
            data_mean=data_mean,
            data_std=data_std,
            data_min=data_min,
            data_max=data_max,
            download_url=download_url,
            auto_download=auto_download,
        )

        assert split in ["train", "val", "test"], "Split must be train, val or test"
        if split == "train":
            folds = [1, 2, 3]
        elif split == "val":
            folds = [4]
        else:
            folds = [5]
        self.modalities = ["s2", "s1-asc"]
        self.nb_split = 1

        reference_date = "2018-09-01"
        self.reference_date = datetime(*map(int, reference_date.split("-")))

        self.meta_patch = gpd.read_file(
            os.path.join(self.root_path, "metadata.geojson")
        )

        self.num_classes = 20

        if folds is not None:
            self.meta_patch = pd.concat(
                [self.meta_patch[self.meta_patch["Fold"] == f] for f in folds]
            )

    def _load_frames(self, folder: str, name) -> torch.Tensor:
        """Read only the frames the model sees from one (T, C, H, W) time series.

        The array is memory-mapped, so the other dates (40-70 per patch) are never
        read from disk; the frames are evenly spaced over the season in time order.
        """
        arr = np.load(
            os.path.join(self.root_path, f"DATA_{folder}", f"{folder}_{name}.npy"),
            mmap_mode="r",
        )
        n = arr.shape[0]
        if self.multi_temporal == 1:
            idx = [n - 1]  # last date
        else:
            idx = torch.linspace(0, n - 1, self.multi_temporal, dtype=torch.long).tolist()
        return torch.from_numpy(np.ascontiguousarray(arr[idx])).to(torch.float32)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """Get the item at index i.

        Returns {"image": {"optical": (C, T, H, W), "sar": (C, T, H, W)},
        "target": (H, W), "metadata": dict}, or (C, H, W) images when
        multi_temporal == 1.

        Reads only S2, S1 ascending and the labels, and only the selected dates.
        The original loader also read the SPOT-6 tile (never returned) and every
        date, and for series longer than 50 dates it first kept 50 random dates in
        random order, so the frames were neither deterministic nor in time order.
        """
        line = self.meta_patch.iloc[i // (self.nb_split * self.nb_split)]
        name = line["ID_PATCH"]
        part = i % (self.nb_split * self.nb_split)
        label = torch.from_numpy(
            np.load(
                os.path.join(self.root_path, "ANNOTATIONS/TARGET_" + str(name) + ".npy")
            )[0].astype(np.int32)
        )
        optical = split_image(self._load_frames("S2", name), self.nb_split, part)
        sar = split_image(self._load_frames("S1A", name), self.nb_split, part)

        optical_ts = rearrange(optical, "t c h w -> c t h w")
        sar_ts = rearrange(sar, "t c h w -> c t h w")
        if self.multi_temporal == 1:
            optical_ts = optical_ts[:, 0]
            sar_ts = sar_ts[:, 0]

        return {
            "image": {"optical": optical_ts, "sar": sar_ts},
            "target": label.to(torch.int64),
            "metadata": {"filename": str(line["ID_PATCH"])},
        }

    def __len__(self) -> int:
        """Return the length of the dataset.

        Returns:
            int: length of the dataset.
        """
        return len(self.meta_patch) * self.nb_split * self.nb_split

    @staticmethod
    def download(self, silent=False):
        if not self.auto_download:
            raise FileNotFoundError(
                f"{self.root_path} does not exist. Set dataset.root_path to your PASTIS-HD copy, "
                "or dataset.auto_download=true to download it from Hugging Face."
            )
        os.makedirs(self.root_path, exist_ok=True)
        snapshot_download(
            repo_id=self.download_url,
            repo_type="dataset",
            revision=_HF_REVISION,
            local_dir=self.root_path,
            # only what this loader reads (S2, S1 ascending, SPOT-6, semantic labels)
            allow_patterns=["metadata.geojson", "NORM_*.json", "ANNOTATIONS/TARGET_*",
                            "DATA_S2/*", "DATA_S1A/*", "DATA_SPOT/*"],
        )
