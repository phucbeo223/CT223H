"""Compatibility imports for existing scripts."""

from skincancer_vit.datasets.transforms import image_transform as image_transform
from skincancer_vit.models.classifier import freeze_backbone as freeze_backbone
from skincancer_vit.models.classifier import (
    get_classifier_parameters as get_classifier_parameters,
)
from skincancer_vit.models.classifier import unfreeze_all as unfreeze_all
from skincancer_vit.models.factory import build_model as build_model
from skincancer_vit.models.registry import DEFAULT_MODELS as DEFAULT_MODELS
from skincancer_vit.models.registry import LARGE_MODELS as LARGE_MODELS
from skincancer_vit.models.registry import LEGACY_MODELS as LEGACY_MODELS
from skincancer_vit.models.registry import MODEL_NAMES as MODEL_NAMES
from skincancer_vit.models.registry import OLDER_VERSION_MODELS as OLDER_VERSION_MODELS
from skincancer_vit.models.registry import TIMM_MODELS as TIMM_MODELS
from skincancer_vit.models.registry import WEIGHTS as WEIGHTS
from skincancer_vit.models.registry import YOLO_MODELS as YOLO_MODELS
from skincancer_vit.models.registry import weight_name as weight_name
from skincancer_vit.models.timm_models import build_timm as build_timm
from skincancer_vit.models.torchvision_models import (
    build_torchvision as build_torchvision,
)
from skincancer_vit.models.yolo import YOLOLogits as YOLOLogits
from skincancer_vit.models.yolo import build_yolo as build_yolo
