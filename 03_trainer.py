# 03_trainer.py

import torch


class Trainer:
    def __init__(
        self,
        model,
        main_loss,
        warmup_loss,
        train_loader,
        val_loader,
        settings,
        snapshot=None,
        device=None,
    ):
        self.settings = settings
        self.snapshot = snapshot
        self.train_loader = train_loader
        self.val_loader = val_loader

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.main_loss = main_loss.to(self.device)
        self.warmup_loss = (
            warmup_loss.to(self.device) if warmup_loss is not None else None
        )

        self.optimizer = None
        self.scheduler = None

        self.history = {
            "warmup_train_loss": [],
            "main_train_loss": [],
            "val_loss": [],
        }

        self.best_val_loss = float("inf")
        self.resume_stage = None
        self.resume_epoch = 0

    def _setup_stage(self, stage):
        """Create the optimizer for this stage. Only main training uses a scheduler."""
        lr_key = "warmup_lr" if stage == "warmup" else "main_lr"

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.settings[lr_key],
        )

        self.scheduler = None
        if stage == "main":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=self.settings["lr_factor"],
                patience=self.settings["lr_patience"],
            )

    def _move_batch_to_device(self, batch):
        inputs, targets = batch
        return (
            inputs.to(self.device, non_blocking=True),
            targets.to(self.device, non_blocking=True),
        )

    def _train_warmup_epoch(self):
        if not callable(getattr(self.model, "forward_warmup", None)):
            raise AttributeError("Warm-up requires model.forward_warmup(images).")

        if self.warmup_loss is None:
            raise ValueError("Warm-up requires a warmup_loss object.")

        self.model.train()
        running_loss = 0.0
        image_count = 0

        for batch in self.train_loader:
            inputs, targets = self._move_batch_to_device(batch)
            self.optimizer.zero_grad(set_to_none=True)

            enhanced, reconstructed = self.model.forward_warmup(inputs)
            loss = self.warmup_loss(inputs, targets, enhanced, reconstructed)

            loss.backward()
            self.optimizer.step()

            batch_size = inputs.size(0)
            running_loss += loss.item() * batch_size
            image_count += batch_size

        if image_count == 0:
            raise ValueError("The training loader produced no images.")

        return running_loss / image_count

    def _train_main_epoch(self):
        self.model.train()
        running_loss = 0.0
        image_count = 0

        for batch in self.train_loader:
            inputs, targets = self._move_batch_to_device(batch)
            self.optimizer.zero_grad(set_to_none=True)

            predictions = self.model(inputs)
            loss = self.main_loss(predictions, targets)

            loss.backward()
            self.optimizer.step()

            batch_size = inputs.size(0)
            running_loss += loss.item() * batch_size
            image_count += batch_size

        if image_count == 0:
            raise ValueError("The training loader produced no images.")

        return running_loss / image_count

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        running_loss = 0.0
        image_count = 0

        for batch in self.val_loader:
            inputs, targets = self._move_batch_to_device(batch)

            predictions = self.model(inputs)
            loss = self.main_loss(predictions, targets)

            batch_size = inputs.size(0)
            running_loss += loss.item() * batch_size
            image_count += batch_size

        if image_count == 0:
            raise ValueError("The validation loader produced no images.")

        return running_loss / image_count

    def _checkpoint_state(self, stage, epoch):
        return {
            "stage": stage,
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "settings": self.settings,
            "best_val_loss": self.best_val_loss,
            "history": self.history,
        }

    def _save_checkpoint(self, filename, stage, epoch):
        if self.snapshot is not None:
            self.snapshot.save(filename, self._checkpoint_state(stage, epoch))

    def fit(self):
        warmup_epochs = self.settings["warmup_epochs"]
        main_epochs = self.settings["main_epochs"]

        # Warm-up: use a fixed learning rate.
        if warmup_epochs > 0 and self.resume_stage != "main":
            if self.resume_stage == "warmup":
                start_epoch = self.resume_epoch + 1
            else:
                self._setup_stage("warmup")
                start_epoch = 1

            for epoch in range(start_epoch, warmup_epochs + 1):
                train_loss = self._train_warmup_epoch()
                self.history["warmup_train_loss"].append(train_loss)

                print(
                    f"Warm-up Epoch {epoch:03d}/{warmup_epochs:03d} "
                    f"| Train Loss: {train_loss:.6f}"
                )
                self._save_checkpoint("warmup_latest.pt", "warmup", epoch)

        if main_epochs == 0:
            return self.history

        # On resume, keep the optimizer and scheduler restored by resume().
        if self.resume_stage == "main":
            start_epoch = self.resume_epoch + 1
        else:
            self._setup_stage("main")
            start_epoch = 1

        print(
            f"Main scheduler: ReduceLROnPlateau "
            f"| factor={self.scheduler.factor} "
            f"| patience={self.scheduler.patience}"
        )

        for epoch in range(start_epoch, main_epochs + 1):
            lr_used = self.optimizer.param_groups[0]["lr"]

            train_loss = self._train_main_epoch()
            val_loss = self.validate()

            self.history["main_train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)

            # One scheduler step per epoch, after validation and before saving.
            self.scheduler.step(val_loss)
            next_lr = self.optimizer.param_groups[0]["lr"]

            print(
                f"Main Epoch {epoch:03d}/{main_epochs:03d} "
                f"| Train Loss: {train_loss:.6f} "
                f"| Val Loss: {val_loss:.6f} "
                f"| LR: {lr_used:.2e}"
            )

            if next_lr < lr_used:
                print(f"  Learning rate reduced to {next_lr:.2e} for the next epoch.")

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._save_checkpoint("main_best.pt", "main", epoch)

            self._save_checkpoint("main_latest.pt", "main", epoch)

        return self.history

    def resume(self):
        if self.snapshot is None:
            raise ValueError("Resuming requires a Checkpoint object.")

        state = self.snapshot.load(device=self.device)
        stage = state.get("stage")

        if stage not in {"warmup", "main"}:
            raise ValueError("Checkpoint stage must be 'warmup' or 'main'.")

        self.model.load_state_dict(state["model_state_dict"])
        self.best_val_loss = state.get("best_val_loss", float("inf"))
        self.history = state.get("history", self.history)
        self.resume_stage = stage
        self.resume_epoch = int(state.get("epoch", 0))

        self._setup_stage(stage)

        optimizer_state = state.get("optimizer_state_dict")
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)

        if stage == "main":
            scheduler_state = state.get("scheduler_state_dict")
            if scheduler_state is not None:
                self.scheduler.load_state_dict(scheduler_state)
            else:
                print("Older checkpoint: scheduler monitoring starts from this resume.")

        print(f"Checkpoint loaded | Stage: {stage} | Epoch: {self.resume_epoch}")
        return state
