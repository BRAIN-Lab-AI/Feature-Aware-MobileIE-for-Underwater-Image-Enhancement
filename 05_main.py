# main.py

import random

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from trainer import Trainer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def check_project_dependencies(
    dataset, model, main_loss, warmup_loss, snapshot, config
):
    if dataset is None:
        raise ValueError("Provide a dataset object.")

    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module.")

    if not isinstance(main_loss, torch.nn.Module):
        raise TypeError("main_loss must be a torch.nn.Module.")

    if warmup_loss is not None and not isinstance(
        warmup_loss, torch.nn.Module
    ):
        raise TypeError("warmup_loss must be a torch.nn.Module.")

    for key in ("warmup_epochs", "main_epochs"):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f"{key} must be a non-negative integer.")

    for key in ("warmup_lr", "main_lr"):
        if not 0 < float(config[key]) < float("inf"):
            raise ValueError(f"{key} must be a positive, finite number.")

    if config["warmup_epochs"] > 0:
        if warmup_loss is None:
            raise ValueError("Warm-up requires a warmup_loss object.")

        if not callable(getattr(model, "forward_warmup", None)):
            raise TypeError("Warm-up requires model.forward_warmup().")

    if snapshot is not None:
        if not all(
            callable(getattr(snapshot, method, None))
            for method in ("save", "load")
        ):
            raise TypeError(
                "The checkpoint object must provide save() and load()."
            )

        if not hasattr(snapshot, "resume_path"):
            raise TypeError(
                "The checkpoint object must have a resume_path attribute."
            )


def create_train_val_test(dataset, settings):
    batch_size = settings["batch_size"]
    val_fraction = float(settings["val_fraction"])
    test_fraction = float(settings["test_fraction"])

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    if not (0 < val_fraction < 1 and 0 < test_fraction < 1):
        raise ValueError(
            "val_fraction and test_fraction must each be between 0 and 1."
        )

    if val_fraction + test_fraction >= 1:
        raise ValueError("The fractions must leave room for training data.")

    total_size = len(dataset)
    val_size = max(1, int(total_size * val_fraction))
    test_size = max(1, int(total_size * test_fraction))
    train_size = total_size - val_size - test_size

    if train_size < 1:
        raise ValueError("Dataset is too small for the selected split.")

    train_set, val_set, test_set = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(settings["seed"]),
    )

    loader_options = {
        "batch_size": batch_size,
        "num_workers": 0,
        "pin_memory": torch.cuda.is_available(),
    }

    train_loader = DataLoader(
        train_set,
        shuffle=True,
        generator=torch.Generator().manual_seed(settings["seed"]),
        **loader_options,
    )

    val_loader = DataLoader(
        val_set,
        shuffle=False,
        **loader_options,
    )

    test_loader = DataLoader(
        test_set,
        shuffle=False,
        **loader_options,
    )

    print(
        f"Image pairs | Train: {train_size} "
        f"| Val: {val_size} | Test: {test_size}"
    )

    return train_loader, val_loader, test_loader


class Main:
    def __init__(
        self,
        dataset,
        model,
        main_loss,
        settings,
        warmup_loss=None,
        snapshot=None,
        device=None,
    ):
        self.settings = settings.copy()
        self.dataset = dataset
        self.model = model
        self.main_loss = main_loss
        self.warmup_loss = warmup_loss
        self.snapshot = snapshot

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        check_project_dependencies(
            self.dataset,
            self.model,
            self.main_loss,
            self.warmup_loss,
            self.snapshot,
            self.settings,
        )

        set_seed(self.settings["seed"])

        (
            self.train_loader,
            self.val_loader,
            self.test_loader,
        ) = create_train_val_test(self.dataset, self.settings)

        self.trainer = Trainer(
            model=self.model,
            main_loss=self.main_loss,
            warmup_loss=self.warmup_loss,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            settings=self.settings,
            snapshot=self.snapshot,
            device=self.device,
        )

        self.history = None
        self._started = False

    def run(self):
        if self._started:
            raise RuntimeError(
                "This experiment has already started. "
                "Create a new Main instance to start or resume another run."
            )

        if self.snapshot is not None and self.snapshot.resume_path is not None:
            self.trainer.resume()

        self._started = True
        self.history = self.trainer.fit()
        return self.history
