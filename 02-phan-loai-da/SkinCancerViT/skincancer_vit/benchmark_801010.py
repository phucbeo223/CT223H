"""Compatibility imports for existing scripts."""

from skincancer_vit.datasets.images import ImageDataset as ImageDataset
from skincancer_vit.datasets.splits import load_splits as load_splits
from skincancer_vit.datasets.splits import split_fingerprint as split_fingerprint
from skincancer_vit.experiment.run import main as main
from skincancer_vit.reporting.files import save_json as save_json
from skincancer_vit.reporting.files import summarize as summarize
from skincancer_vit.reporting.metrics import calculate_metrics as calculate_metrics
from skincancer_vit.reporting.metrics import predict as predict
from skincancer_vit.training.epoch import TrainingDeadline as TrainingDeadline
from skincancer_vit.training.epoch import autocast_dtype as autocast_dtype
from skincancer_vit.training.epoch import train_epoch as train_epoch
from skincancer_vit.training.epoch import update_early_stopping as update_early_stopping
from skincancer_vit.training.freezing import (
    freeze_parameter_prefix as freeze_parameter_prefix,
)
from skincancer_vit.training.freezing import (
    frozen_parameter_digest as frozen_parameter_digest,
)
from skincancer_vit.training.freezing import masked_gradient as masked_gradient
from skincancer_vit.training.freezing import protect_boundary as protect_boundary
from skincancer_vit.training.runner import run_model as run_model

if __name__ == "__main__":
    main()
